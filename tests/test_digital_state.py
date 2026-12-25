from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from data.drift import DRIFT_START_S, DRIFTED_FLOW, add_flow_drift, add_slow_clogging
from data.faults import (
    add_error_codes,
    add_supply_wobble,
    freeze,
    glitch,
    report_zero,
    shift,
    silence,
)
from data.generate import FAN_SPEED, add_sensor_faults, simulate_truth
from data.mismatch import ALL_EFFECTS, rerun_real_rack
from data.racks import coupling_matrix, simulate_racks
from estimation.digital_state import (
    ModelVersion,
    calibrate_first_day,
    run_digital_state,
    run_versions,
    trusted_readings,
)


def rmse_day_2(state: pd.DataFrame, truth: pd.DataFrame) -> float:
    is_day_2 = truth["time_s"] >= 24 * 3600
    return float(np.sqrt(((state["temp_return_est"] - truth["temp_return"])[is_day_2] ** 2).mean()))


def share_within_margin(state: pd.DataFrame, truth: pd.DataFrame) -> float:
    is_day_2 = truth["time_s"] >= 24 * 3600
    error = (state["temp_return_est"] - truth["temp_return"]).abs()
    return float((error <= 2 * state["temp_return_std"])[is_day_2].mean())


def test_healthy_rack_has_only_the_day_1_calibration(truth, measurements):
    state, versions = run_digital_state(measurements)

    assert [version.version for version in versions] == [1, 2]
    assert rmse_day_2(state, truth) < 0.08


def test_wrong_assumed_flow_is_corrected_on_day_1():
    truth = simulate_truth(air_mass_flow=1.4)

    state, versions = run_digital_state(add_sensor_faults(truth))

    assert len(versions) == 2
    assert versions[1].air_mass_flow == pytest.approx(1.4, rel=0.005)
    assert rmse_day_2(state, truth) < 0.08


def test_clogged_filter_creates_a_version_with_the_new_air_flow(truth):
    clogged = add_flow_drift(truth)

    state, versions = run_digital_state(add_sensor_faults(clogged))

    assert len(versions) == 3
    assert versions[-1].valid_from_s > DRIFT_START_S
    assert versions[-1].air_mass_flow == pytest.approx(DRIFTED_FLOW, rel=0.02)
    assert versions[-1].uses_thermometer
    assert "-9% since day 1" in versions[-1].reason or "-10% since day 1" in versions[-1].reason
    is_recalibrated = state["model_version"] == 3
    error = (state["temp_return_est"] - clogged["temp_return"])[is_recalibrated]
    assert error.abs().max() < 0.5


def test_slow_clogging_is_followed_to_the_end():
    # Every change is small and easy to take for a wrong sensor
    truth = add_slow_clogging(simulate_truth(n_days=6), loss_per_day=0.05)

    state, versions = run_digital_state(add_sensor_faults(truth))

    sure = {version.reason.split(",")[0] for version in versions[2:] if version.knows_cause}
    assert sure == {"air flow changed"}
    # The alarm needs 0.25 degC, so the model is late by about 3 % of the air flow
    assert versions[-1].air_mass_flow == pytest.approx(truth["air_mass_flow"].iloc[-1], rel=0.05)
    assert rmse_day_2(state, truth) < 0.4


def test_unclear_alarm_is_explained_when_the_silent_witness_is_back(truth, measurements):
    broken = shift(measurements, "it_heat_meas", 1500.0, start_h=36)
    broken = silence(broken, "temp_server_meas", 30, 41)

    state, versions = run_digital_state(broken)

    assert [version.version for version in versions] == [1, 2, 3, 4]
    assert [version.knows_cause for version in versions] == [True, True, False, True]
    unclear, clear = versions[2:]
    assert unclear.reason.startswith("cannot tell: power meter is wrong or thermometer is wrong")
    assert clear.reason.startswith("power meter is wrong")
    assert unclear.reason.split("alarm")[1] == clear.reason.split("alarm")[1]  # the same alarm
    assert 41 * 3600 < clear.valid_from_s < 45 * 3600
    is_after = state["time_s"] >= clear.valid_from_s
    assert rmse_day_2(state[is_after], truth[is_after]) < 0.08
    assert state["temp_return_std"].iloc[-1] < 0.1  # the doubt is gone


@pytest.mark.parametrize("fault", ["shifted up", "shifted down", "frozen"])
def test_broken_thermometer_does_not_change_the_model(fault, truth, measurements):
    if fault == "frozen":
        broken = freeze(measurements, "temp_return_meas", start_h=36)
    else:
        offset = 1.0 if fault == "shifted up" else -1.0
        broken = shift(measurements, "temp_return_meas", offset, start_h=30)

    state, versions = run_digital_state(broken)

    assert not versions[-1].uses_thermometer
    verdict = "thermometer is frozen" if fault == "frozen" else "thermometer is wrong"
    assert versions[-1].reason.startswith(verdict)
    assert versions[-1].air_mass_flow == versions[1].air_mass_flow
    assert rmse_day_2(state, truth) < 0.12


@pytest.mark.parametrize("fault", ["silent", "frozen"])
def test_server_thermometer_replaces_a_broken_power_meter(fault, truth, measurements):
    if fault == "frozen":
        broken = freeze(measurements, "it_heat_meas", start_h=31.8)
    else:
        broken = silence(measurements, "it_heat_meas", 31.8, 33)

    state, versions = run_digital_state(broken)

    assert len(versions) == 2
    assert rmse_day_2(state, truth) < 0.08  # as good as with the power meter


def test_slow_power_meter_is_not_a_silent_one(measurements):
    model = calibrate_first_day(measurements[:8640])[-1]
    is_read = measurements["time_s"] % 60 == 0
    slow = measurements.assign(it_heat_meas=measurements["it_heat_meas"].where(is_read))

    trusted = trusted_readings(slow, model)

    pd.testing.assert_series_equal(trusted["it_heat_meas"], slow["it_heat_meas"])


def test_server_thermometer_is_not_used_before_it_is_calibrated(truth, measurements):
    broken = silence(measurements, "it_heat_meas", 10, 14)

    state, _ = run_digital_state(broken)

    is_silent = state["time_s"].between(10.5 * 3600, 14 * 3600)
    error = (state["temp_return_est"] - truth["temp_return"])[is_silent]
    assert abs(error.mean()) < 0.1  # the thermometer alone is noisy, but right on average


@pytest.mark.parametrize("offset", [1.0, -1.0, 0.5])
def test_wrong_inlet_sensor_is_corrected_and_the_thermometer_stays(offset, truth, measurements):
    broken = shift(measurements, "temp_inlet_meas", offset, start_h=36)

    state, versions = run_digital_state(broken)

    assert len(versions) == 3
    assert versions[-1].uses_thermometer
    assert versions[-1].inlet_offset == pytest.approx(-offset, abs=0.2)
    assert versions[-1].air_mass_flow == versions[1].air_mass_flow
    assert rmse_day_2(state, truth) < 0.2


@pytest.mark.parametrize("offset", [1500.0, -1500.0])
def test_wrong_power_meter_is_replaced_by_the_server_thermometer(offset, truth, measurements):
    broken = shift(measurements, "it_heat_meas", offset, start_h=36)

    state, versions = run_digital_state(broken)

    assert [version.uses_power_meter for version in versions] == [True, True, False]
    assert versions[-1].reason.startswith("power meter is wrong")
    assert versions[-1].uses_thermometer
    # The load falls to 6 kW at 44 h, where 1.5 kW is a much larger share of it
    is_after = state["time_s"] >= versions[-1].valid_from_s
    assert rmse_day_2(state[is_after], truth[is_after]) < 0.08


@pytest.mark.parametrize("sensor", ["it_heat_meas", "temp_return_meas"])
def test_without_the_server_thermometer_the_margin_covers_both_causes(sensor, truth, measurements):
    offset = 1500.0 if sensor == "it_heat_meas" else 1.0
    broken = shift(measurements, sensor, offset, start_h=36)

    state, versions = run_digital_state(silence(broken, "temp_server_meas", 0, 48))

    assert "cannot tell: power meter is wrong or thermometer is wrong" in versions[-1].reason
    assert not versions[-1].knows_cause
    assert state["temp_return_std"].iloc[-1] > 0.5
    assert share_within_margin(state, truth) > 0.95


def test_doubt_stays_when_the_thermometer_dies(truth, measurements):
    broken = shift(measurements, "it_heat_meas", 1500.0, start_h=36)
    broken = silence(broken, "temp_server_meas", 0, 48)

    state, versions = run_digital_state(silence(broken, "temp_return_meas", 40, 48))

    assert not versions[-1].knows_cause
    assert share_within_margin(state, truth) > 0.95


def test_margin_is_narrow_when_the_cause_is_known(truth, measurements):
    broken = shift(measurements, "temp_return_meas", 1.0, start_h=36)

    state, versions = run_digital_state(broken)

    is_after = state["time_s"] >= versions[-1].valid_from_s
    assert state["temp_return_std"][is_after].max() < 0.2
    assert share_within_margin(state, truth) > 0.9


def test_frozen_thermometer_does_not_make_the_margin_wider(measurements):
    healthy, _ = run_digital_state(measurements)
    state, _ = run_digital_state(freeze(measurements, "temp_return_meas", start_h=36))

    is_late = state["time_s"] >= 38 * 3600
    assert state["temp_return_std"][is_late].max() < 3 * healthy["temp_return_std"][is_late].max()


@pytest.mark.parametrize("sensor", ["temp_inlet_meas", "temp_return_meas"])
def test_sensors_that_differ_from_the_start_give_no_alarm(sensor, measurements):
    healthy, _ = run_digital_state(measurements)

    state, versions = run_digital_state(shift(measurements, sensor, 0.5, start_h=0))

    assert len(versions) == 2
    # The twin follows the thermometer, so nobody sees if it is the thermometer that is wrong
    offset = 0.5 if sensor == "temp_return_meas" else 0.0
    difference = (state["temp_return_est"] - healthy["temp_return_est"])[8640:]
    assert difference.to_numpy() == pytest.approx(offset, abs=0.05)


def test_inlet_sensor_that_differs_from_the_start_is_not_blamed_later(truth, measurements):
    differs = shift(measurements, "temp_inlet_meas", 0.5, start_h=0)

    state, versions = run_digital_state(shift(differs, "temp_return_meas", 0.7, start_h=36))

    assert not versions[-1].uses_thermometer
    assert versions[-1].inlet_offset == versions[1].inlet_offset
    assert rmse_day_2(state, truth) < 0.12


def test_frozen_inlet_sensor_is_not_used(truth):
    wobbling = add_supply_wobble(truth, amplitude=0.5)
    broken = freeze(add_sensor_faults(wobbling), "temp_inlet_meas", start_h=36)

    state, versions = run_digital_state(broken)

    assert len(versions) == 2
    assert rmse_day_2(state, wobbling) < 0.25


def test_second_fault_is_found_after_the_first_one(truth, measurements):
    two_faults = shift(measurements, "temp_inlet_meas", 1.0, start_h=30)
    two_faults = shift(two_faults, "temp_return_meas", 1.0, start_h=38)

    _, versions = run_digital_state(two_faults)

    reasons = [version.reason.split(",")[0] for version in versions[2:]]
    assert reasons == ["inlet sensor is wrong", "thermometer is wrong"]


@pytest.mark.parametrize("sensor", ["it_heat_meas", "fan_speed_meas", "temp_supply_meas",
                                    "temp_inlet_meas", "air_mass_flow_meas", "temp_return_meas",
                                    "temp_server_meas"])
def test_sensor_that_dies_during_an_alarm_does_not_stop_the_twin(sensor, truth):
    clogged = add_flow_drift(truth)  # alarm after 36.1 h
    broken = silence(add_sensor_faults(clogged), sensor, 36.1, 48)

    state, _ = run_digital_state(broken)

    assert state.notna().all().all()
    assert rmse_day_2(state, clogged) < 1.1


def test_no_false_alarm_when_the_supply_air_wobbles(truth):
    wobbling = add_supply_wobble(truth, amplitude=0.5)

    state, versions = run_digital_state(add_sensor_faults(wobbling))

    assert len(versions) == 2
    assert rmse_day_2(state, wobbling) < 0.1


def test_no_false_alarm_with_the_pi_controller(controlled_truth):
    state, versions = run_digital_state(add_sensor_faults(controlled_truth))

    assert len(versions) == 2
    assert rmse_day_2(state, controlled_truth) < 0.08


def test_no_false_alarm_from_error_codes(measurements):
    _, versions = run_digital_state(add_error_codes(measurements, share=0.01))

    assert len(versions) == 2


def test_constant_load_keeps_the_assumed_c(truth):
    steady_truth = truth.assign(it_heat=15_000, temp_return=32.0)

    _, versions = run_digital_state(add_sensor_faults(steady_truth))

    assert versions[1].heat_capacitance == versions[0].heat_capacitance
    assert "too constant" in versions[1].reason


def test_constant_error_of_the_flow_meter_does_not_matter(truth):
    measurements = add_sensor_faults(add_flow_drift(truth))
    measurements["air_mass_flow_meas"] *= 1.06

    _, versions = run_digital_state(measurements)

    assert versions[-1].uses_thermometer
    assert versions[-1].air_mass_flow == pytest.approx(DRIFTED_FLOW, rel=0.02)


def test_healthy_racks_give_no_alarm(racks_truth, racks_measurements):
    state, versions = run_digital_state(racks_measurements)

    assert [(version.rack_id, version.version) for version in versions] == [
        (1, 1), (1, 2), (2, 1), (2, 2), (3, 1), (3, 2)
    ]
    assert state[["time_s", "rack_id"]].equals(racks_measurements[["time_s", "rack_id"]])
    assert rmse_day_2(state, racks_truth) < 0.08


def test_only_the_clogged_rack_gets_a_new_version():
    truth = simulate_racks(coupling_matrix(3), clogged_rack=2)

    state, versions = run_digital_state(add_sensor_faults(truth))

    changes = [version for version in versions if version.version > 2]
    assert [change.rack_id for change in changes] == [2]
    assert changes[0].air_mass_flow == pytest.approx(DRIFTED_FLOW, rel=0.02)
    is_neighbour = truth["rack_id"] != 2
    assert rmse_day_2(state[is_neighbour], truth[is_neighbour]) < 0.08


def test_rack_that_gets_warm_air_from_its_neighbours_is_not_broken():
    # 3 times the usual coupling: the inlet of rack 2 gets warmer by up to 3 degC
    truth = simulate_racks(coupling_matrix(3, 0.15))
    is_rack_2 = truth["rack_id"] == 2
    assert truth["temp_inlet"][is_rack_2].max() > 25

    state, versions = run_digital_state(add_sensor_faults(truth))

    assert len(versions) == 6
    assert rmse_day_2(state[is_rack_2], truth[is_rack_2]) < 0.08


def test_wrong_inlet_sensor_is_found_between_warm_racks(racks_truth, racks_measurements):
    broken = shift(racks_measurements, "temp_inlet_meas", 1.0, start_h=36, rack_id=2)

    state, versions = run_digital_state(broken)

    changes = [version for version in versions if version.version > 2]
    assert [change.rack_id for change in changes] == [2]
    assert changes[0].inlet_offset == pytest.approx(-1, abs=0.2)
    assert rmse_day_2(state, racks_truth) < 0.15


def test_wrong_power_meter_is_found_in_the_right_rack(racks_truth, racks_measurements):
    broken = shift(racks_measurements, "it_heat_meas", 1500.0, start_h=36, rack_id=2)

    state, versions = run_digital_state(broken)

    changes = [version for version in versions if version.version > 2]
    assert [change.rack_id for change in changes] == [2]
    assert changes[0].reason.startswith("power meter is wrong")
    assert rmse_day_2(state, racks_truth) < 0.15


@pytest.mark.parametrize("known_h", [36.4, 40.0])
def test_state_never_uses_data_from_the_future(known_h, measurements):
    # 36.4 h: after the alarm, before the first answer. 40 h: the twin still waits for a clear one
    broken = shift(measurements, "it_heat_meas", 1500.0, start_h=36)
    broken = silence(broken, "temp_server_meas", 30, 41)
    n_known = int(known_h * 360)

    full, _ = run_digital_state(broken)
    known, _ = run_digital_state(broken[:n_known])

    pd.testing.assert_frame_equal(known, full[:n_known])


def test_state_can_be_rebuilt_from_the_saved_log(tmp_path, truth):
    measurements = add_sensor_faults(add_flow_drift(truth))
    state, versions = run_digital_state(measurements)
    path = tmp_path / "model_versions.csv"
    pd.DataFrame([asdict(version) for version in versions]).to_csv(path, index=False)

    saved = [ModelVersion(**row) for row in pd.read_csv(path).to_dict("records")]

    pd.testing.assert_frame_equal(run_versions(measurements, saved), state)


@pytest.mark.parametrize("start_h", [30, 36])
def test_thermometer_is_used_again_after_a_glitch(start_h, measurements):
    broken = glitch(measurements, "temp_return_meas", 1.0, start_h, start_h + 1.5)

    _, versions = run_digital_state(broken)

    assert not versions[2].uses_thermometer
    assert versions[-1].uses_thermometer
    assert versions[-1].air_mass_flow == versions[1].air_mass_flow


@pytest.mark.parametrize("duration_h", [1 / 3, 1.5])
def test_rack_is_as_before_after_a_glitch_of_the_inlet_sensor(duration_h, measurements):
    broken = glitch(measurements, "temp_inlet_meas", 2.0, 30, 30 + duration_h)

    _, versions = run_digital_state(broken)

    assert len(versions) > 2
    assert versions[-1].uses_thermometer
    assert versions[-1].inlet_offset == pytest.approx(versions[1].inlet_offset, abs=0.1)


def test_wrong_thermometer_for_20_min_gives_no_alarm(measurements):
    broken = glitch(measurements, "temp_return_meas", 1.0, 30, 30 + 1 / 3)

    _, versions = run_digital_state(broken)

    assert len(versions) == 2


def test_healthy_rack_that_is_not_model_a_gives_no_alarm(truth):
    # With the old alarm (0.3 degC in 30 min) the first hour after a load step was enough
    real = rerun_real_rack(truth, ALL_EFFECTS)
    measurements = add_sensor_faults(real.assign(temp_return=real["temp_sensor"]), seed=18)

    _, versions = run_digital_state(measurements)

    assert len(versions) == 2


def test_fan_with_a_fixed_speed_does_not_hide_a_clogged_filter(truth):
    # The sensor of such a fan repeats one value for days, it looked frozen before
    clogged = add_flow_drift(truth)
    measurements = add_sensor_faults(clogged).assign(fan_speed_meas=FAN_SPEED)

    state, versions = run_digital_state(measurements)

    assert versions[-1].air_mass_flow == pytest.approx(DRIFTED_FLOW, rel=0.02)
    assert rmse_day_2(state, clogged) < 0.2


def test_fault_after_a_glitch_is_still_found(truth):
    clogged = add_flow_drift(truth)  # from 36 h on
    broken = glitch(add_sensor_faults(clogged), "temp_return_meas", 1.0, 26, 28)

    state, versions = run_digital_state(broken)

    assert versions[-1].air_mass_flow == pytest.approx(DRIFTED_FLOW, rel=0.02)
    assert rmse_day_2(state, clogged) < 0.2


@pytest.mark.parametrize("sensor", ["temp_return_meas", "it_heat_meas"])
def test_fault_that_shows_less_at_night_is_not_forgotten(sensor):
    # Without the server thermometer both faults stay unclear, at night they are 2 times smaller
    truth = simulate_truth(n_days=4)
    broken = add_sensor_faults(truth).assign(temp_server_meas=np.nan)
    is_after = broken["time_s"] >= 36 * 3600
    share = 0.04 if sensor == "it_heat_meas" else 0.4 / 32  # 0.4 degC during the day
    broken[sensor] *= 1 + share * is_after

    _, versions = run_digital_state(broken)

    assert not versions[-1].uses_thermometer


@pytest.mark.parametrize("sensor", ["temp_return_meas", "it_heat_meas"])
def test_day_1_without_a_sensor_keeps_the_assumptions(sensor, truth, measurements):
    state, versions = run_digital_state(silence(measurements, sensor, 0, 24))

    assert "assumptions kept" in versions[1].reason
    assert versions[1].air_mass_flow == versions[0].air_mass_flow
    assert state["temp_return_est"].notna().all()
    assert rmse_day_2(state, truth) < 0.1


def test_first_minutes_of_a_live_run_have_a_state(measurements):
    state, versions = run_digital_state(measurements[:24])

    assert [version.version for version in versions] == [1]
    assert state.notna().all().all()


def test_frozen_fan_sensor_does_not_change_the_model(controlled_truth):
    # Frozen just before the load step: the real fans get 2.5 times faster, the reading does not
    broken = freeze(add_sensor_faults(controlled_truth), "fan_speed_meas", start_h=31.8)

    state, versions = run_digital_state(broken)

    assert len(versions) == 2
    assert rmse_day_2(state, controlled_truth) < 0.5  # as good as the thermometer alone


def test_fan_sensor_that_shows_zero_does_not_matter_without_the_thermometer(truth, measurements):
    # With a dropped thermometer nothing can correct the model, 0 air flow would give 250 degC
    broken = shift(measurements, "temp_return_meas", 1.0, start_h=30)
    broken = report_zero(broken, "fan_speed_meas", 36, 37)

    state, versions = run_digital_state(broken)

    assert not versions[2].uses_thermometer
    assert rmse_day_2(state, truth) < 0.15


def test_wrong_thermometer_still_shows_that_something_else_has_happened(truth, measurements):
    # The thermometer is dropped at about 31 h, at 36 h the power meter shows too little as well
    one = shift(measurements, "temp_return_meas", 1.0, start_h=30)
    two = shift(one, "it_heat_meas", -1500.0, start_h=36)

    state_one, versions = run_digital_state(one)
    state_two, _ = run_digital_state(two)

    assert versions[-1].reason.startswith("thermometer is wrong")
    assert versions[-1].thermometer_offset == pytest.approx(1.0, abs=0.15)
    is_after = truth["time_s"] > 37 * 3600
    error = (state_two["temp_return_est"] - truth["temp_return"]).abs()[is_after]
    assert error.mean() > 0.7  # nobody corrects the model any more
    assert (error <= 2 * state_two["temp_return_std"][is_after]).mean() > 0.95
    assert state_one["temp_return_std"][is_after].mean() < 0.15  # one fault: no wider margin


def test_frozen_thermometer_does_not_change_the_margin(measurements):
    state, versions = run_digital_state(freeze(measurements, "temp_return_meas", 30))

    assert np.isnan(versions[-1].thermometer_offset)
    assert state["temp_return_std"].notna().all()
