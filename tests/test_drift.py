import numpy as np
import pandas as pd
import pytest

from data.drift import DRIFT_START_S, DRIFTED_FLOW, add_flow_drift, add_slow_clogging
from data.faults import silence
from data.generate import add_sensor_faults, simulate_truth
from estimation.calibrate import calibrate
from estimation.drift import (
    RECALIBRATION_READINGS,
    collect_window,
    detect_drift,
    metered_flow,
    typical_residual,
)
from estimation.kalman import run_kalman_filter
from scripts.one_rack_check import AIR_MASS_FLOW, HEAT_CAPACITANCE


@pytest.fixture(scope="module")
def drifted(truth):
    return add_sensor_faults(add_flow_drift(truth))


def test_slow_clogging_grows_every_day():
    truth = simulate_truth(n_days=4)

    clogged = add_slow_clogging(truth, loss_per_day=0.1)

    noon = clogged[clogged["time_s"] % 86_400 == 18 * 3600]  # the end of the day load is near
    loss = 1 - noon["air_mass_flow"] / AIR_MASS_FLOW
    assert loss.to_numpy() == pytest.approx([0, 0.075, 0.175, 0.275])
    # 10 degC above the supply air of 22 degC when the filter is clean
    assert noon["temp_return"].to_numpy() == pytest.approx(22 + 10 / (1 - loss), abs=0.05)


def shifted_sensor(offset: float) -> tuple[pd.DataFrame, pd.Series]:
    """Two hours of an estimate of 30 degC and a sensor that is wrong by offset after 1 h."""
    time_s = np.arange(0, 7200, 10)
    noise = np.random.default_rng(0).normal(0, 0.5, len(time_s))
    readings = 30 + offset * (time_s >= 3600) + noise
    table = pd.DataFrame({"time_s": time_s, "temp_return_meas": readings})
    return table, pd.Series(30.0, index=table.index)


@pytest.mark.parametrize("offset", [0.5, -0.5])
def test_shift_above_the_threshold_gives_an_alarm(offset):
    alarm_s = detect_drift(*shifted_sensor(offset))

    assert alarm_s is not None
    assert 3600 < alarm_s < 3600 + 3600


@pytest.mark.parametrize("offset", [0.0, 0.15, -0.15])
def test_small_shift_gives_no_alarm(offset):
    assert detect_drift(*shifted_sensor(offset)) is None


def test_error_codes_give_no_alarm():
    table, estimates = shifted_sensor(0.0)
    table.loc[::50, "temp_return_meas"] = 85.0

    assert detect_drift(table, estimates) is None


@pytest.mark.parametrize("period_steps", [2, 3, 6, 9])
def test_slow_thermometer_gives_an_alarm_too(period_steps):
    table, estimates = shifted_sensor(1.0)
    is_reading = np.arange(len(table)) % period_steps == 0
    table["temp_return_meas"] = table["temp_return_meas"].where(is_reading)

    alarm_s = detect_drift(table, estimates)

    assert alarm_s is not None
    assert 3600 < alarm_s < 3600 + 3600


def test_no_residual_after_half_a_window_of_silence():
    table, estimates = shifted_sensor(0.0)
    readings = table["temp_return_meas"].where(table["time_s"] < 3600)

    residual = typical_residual(readings, estimates)

    silent_s = residual[table["time_s"] >= 3600].isna().idxmax() * 10 - 3600
    assert silent_s == pytest.approx(900 + 90, abs=20)  # half of 30 min, silent after 90 s


def test_healthy_rack_gives_no_alarm(measurements):
    assert detect_drift(measurements, run_kalman_filter(measurements)["temp_return_est"]) is None


def test_clogged_filter_is_detected_within_half_an_hour(drifted):
    alarm_s = detect_drift(drifted, run_kalman_filter(drifted)["temp_return_est"])

    assert alarm_s is not None
    assert DRIFT_START_S < alarm_s < DRIFT_START_S + 1800


def test_recalibration_finds_the_new_air_flow(drifted):
    window = collect_window(drifted, DRIFT_START_S + 900)

    assert calibrate(window, HEAT_CAPACITANCE, inlet_offset=0.0).air_mass_flow == pytest.approx(
        DRIFTED_FLOW, rel=0.02
    )


def test_window_waits_until_the_sensors_work_again(measurements):
    alarm_s = 30 * 3600
    broken = silence(measurements, "it_heat_meas", 30, 31)

    window = collect_window(broken, alarm_s)

    assert window["time_s"].iloc[-1] > 31.5 * 3600
    assert window["temp_return_meas"].count() >= RECALIBRATION_READINGS


def test_no_window_when_the_data_end_too_early(measurements):
    assert collect_window(measurements, measurements["time_s"].iloc[-1] - 600) is None


def test_flow_meter_shows_the_loss_of_air_flow(measurements, drifted):
    is_after = drifted["time_s"] >= DRIFT_START_S

    assert metered_flow(measurements) == pytest.approx(AIR_MASS_FLOW, rel=0.01)
    assert metered_flow(drifted[is_after]) == pytest.approx(DRIFTED_FLOW, rel=0.01)


def test_gap_in_the_flow_meter_does_not_change_the_metered_flow(controlled_truth):
    # The controller runs the fans faster during the day, so the mean fan speed of the whole day
    # does not belong to the readings of the night
    day_1 = add_sensor_faults(controlled_truth)[:8640]
    without_day = silence(day_1, "air_mass_flow_meas", 8, 20)

    assert metered_flow(without_day) == pytest.approx(metered_flow(day_1), rel=0.01)


def test_silent_flow_meter_has_no_metered_flow(measurements):
    assert np.isnan(metered_flow(measurements.assign(air_mass_flow_meas=np.nan)))
