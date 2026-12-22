import numpy as np

from data.generate import FAILURE_END_S, FAILURE_START_S, add_sensor_faults, simulate_truth
from estimation.kalman import run_kalman_filter


def test_filter_is_better_than_sensor():
    truth = simulate_truth()
    measurements = add_sensor_faults(truth)

    filter_error = run_kalman_filter(measurements) - truth["temp_return"]
    sensor_error = measurements["temp_return_meas"] - truth["temp_return"]

    assert filter_error.std() < 0.2 * sensor_error.std()


def test_filter_works_during_sensor_failure():
    truth = simulate_truth()
    measurements = add_sensor_faults(truth)
    is_failure = (truth["time_s"] >= FAILURE_START_S) & (truth["time_s"] < FAILURE_END_S)

    estimates = run_kalman_filter(measurements)

    assert measurements.loc[is_failure, "temp_return_meas"].isna().all()
    assert np.abs(estimates - truth["temp_return"])[is_failure].max() < 0.5