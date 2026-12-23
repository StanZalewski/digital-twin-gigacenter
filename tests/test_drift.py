import pytest

from data.drift import DRIFT_START_S, DRIFTED_FLOW, add_flow_drift
from data.generate import add_sensor_faults, simulate_truth
from estimation.drift import RECALIBRATION_S, calibrate_air_flow, detect_drift
from estimation.kalman import run_kalman_filter


def test_no_alarm_without_drift():
    measurements = add_sensor_faults(simulate_truth())

    assert detect_drift(measurements, run_kalman_filter(measurements)) is None


def test_drift_is_detected_within_one_hour():
    measurements = add_sensor_faults(add_flow_drift(simulate_truth()))

    alarm_s = detect_drift(measurements, run_kalman_filter(measurements))

    assert alarm_s is not None
    assert DRIFT_START_S < alarm_s < DRIFT_START_S + 3600


def test_recalibration_finds_new_air_flow():
    measurements = add_sensor_faults(add_flow_drift(simulate_truth()))
    start_s = DRIFT_START_S + 1800
    time_s = measurements["time_s"]
    window = measurements[(time_s >= start_s) & (time_s < start_s + RECALIBRATION_S)]

    assert calibrate_air_flow(window) == pytest.approx(DRIFTED_FLOW, rel=0.02)
