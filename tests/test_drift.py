import numpy as np
import pandas as pd
import pytest

from data.drift import DRIFT_START_S, DRIFTED_FLOW, add_flow_drift
from data.faults import silence
from data.generate import add_sensor_faults
from estimation.calibrate import calibrate
from estimation.drift import (
    RECALIBRATION_READINGS,
    collect_window,
    detect_drift,
    is_flow_change,
    metered_flow,
)
from estimation.kalman import run_kalman_filter
from scripts.one_rack_check import AIR_MASS_FLOW, HEAT_CAPACITANCE


@pytest.fixture(scope="module")
def drifted(truth):
    return add_sensor_faults(add_flow_drift(truth))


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
    assert 3600 < alarm_s < 3600 + 1800


@pytest.mark.parametrize("offset", [0.0, 0.15, -0.15])
def test_small_shift_gives_no_alarm(offset):
    assert detect_drift(*shifted_sensor(offset)) is None


def test_error_codes_give_no_alarm():
    table, estimates = shifted_sensor(0.0)
    table.loc[::50, "temp_return_meas"] = 85.0

    assert detect_drift(table, estimates) is None


def test_healthy_rack_gives_no_alarm(measurements):
    assert detect_drift(measurements, run_kalman_filter(measurements)["temp_return_est"]) is None


def test_clogged_filter_is_detected_within_half_an_hour(drifted):
    alarm_s = detect_drift(drifted, run_kalman_filter(drifted)["temp_return_est"])

    assert alarm_s is not None
    assert DRIFT_START_S < alarm_s < DRIFT_START_S + 1800


def test_recalibration_finds_the_new_air_flow(drifted):
    window = collect_window(drifted, DRIFT_START_S + 900)

    assert calibrate(window, HEAT_CAPACITANCE).air_mass_flow == pytest.approx(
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


@pytest.mark.parametrize(
    ("metered", "expected"),
    [(1.34, True), (1.49, False), (np.nan, True)],
    ids=["meter also dropped", "meter did not move", "no meter"],
)
def test_flow_meter_decides_who_is_wrong(metered, expected):
    assert is_flow_change(old_flow=1.49, new_flow=1.35, metered=metered) is expected
