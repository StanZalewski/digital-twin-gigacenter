from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from data.drift import DRIFT_START_S, DRIFTED_FLOW, add_flow_drift
from data.faults import add_error_codes, add_supply_wobble, freeze, shift, silence
from data.generate import add_sensor_faults, simulate_truth
from estimation.digital_state import ModelVersion, run_digital_state, run_versions

DAY_2 = 8640  # row


def rmse_day_2(state: pd.DataFrame, truth: pd.DataFrame) -> float:
    return float(np.sqrt(((state["temp_return_est"] - truth["temp_return"])[DAY_2:] ** 2).mean()))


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
    is_recalibrated = state["model_version"] == 3
    error = (state["temp_return_est"] - clogged["temp_return"])[is_recalibrated]
    assert error.abs().max() < 0.5


@pytest.mark.parametrize("fault", ["shifted up", "shifted down", "frozen"])
def test_broken_thermometer_does_not_change_the_model(fault, truth, measurements):
    if fault == "frozen":
        broken = freeze(measurements, "temp_return_meas", start_h=36)
    else:
        offset = 1.0 if fault == "shifted up" else -1.0
        broken = shift(measurements, "temp_return_meas", offset, start_h=30)

    state, versions = run_digital_state(broken)

    assert not versions[-1].uses_thermometer
    assert versions[-1].air_mass_flow == versions[1].air_mass_flow
    assert rmse_day_2(state, truth) < 0.12


@pytest.mark.parametrize("fault", ["silent", "frozen"])
def test_broken_power_meter_is_not_blamed_on_the_thermometer(fault, truth, measurements):
    if fault == "frozen":
        broken = freeze(measurements, "it_heat_meas", start_h=31.8)
    else:
        broken = silence(measurements, "it_heat_meas", 31.8, 33)

    state, versions = run_digital_state(broken)

    assert len(versions) == 2
    assert rmse_day_2(state, truth) < 0.5  # as good as the thermometer alone


@pytest.mark.parametrize("sensor", ["it_heat_meas", "fan_speed_meas", "temp_supply_meas",
                                    "air_mass_flow_meas", "temp_return_meas"])
def test_sensor_that_dies_during_an_alarm_does_not_stop_the_twin(sensor, truth):
    clogged = add_flow_drift(truth)  # alarm after 36.1 h
    broken = silence(add_sensor_faults(clogged), sensor, 36.1, 48)

    state, _ = run_digital_state(broken)

    assert state.notna().all().all()
    assert rmse_day_2(state, clogged) < 1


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


def test_state_never_uses_data_from_the_future(truth):
    measurements = add_sensor_faults(add_flow_drift(truth))
    n_known = 13_100  # 36.4 h, after the alarm, before the new version is ready

    full, _ = run_digital_state(measurements)
    known, _ = run_digital_state(measurements[:n_known])

    pd.testing.assert_frame_equal(known, full[:n_known])


def test_state_can_be_rebuilt_from_the_saved_log(tmp_path, truth):
    measurements = add_sensor_faults(add_flow_drift(truth))
    state, versions = run_digital_state(measurements)
    path = tmp_path / "model_versions.csv"
    pd.DataFrame([asdict(version) for version in versions]).to_csv(path, index=False)

    saved = [ModelVersion(**row) for row in pd.read_csv(path).to_dict("records")]

    pd.testing.assert_frame_equal(run_versions(measurements, saved), state)
