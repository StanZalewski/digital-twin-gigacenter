import numpy as np
import pandas as pd
import pytest

from data.faults import add_error_codes, report_zero, silence
from data.generate import FAILURE_END_S, FAILURE_START_S, add_sensor_faults, simulate_truth
from data.sync import synchronize
from estimation.inputs import ModelInputs
from estimation.kalman import START_TEMP, correct, predict, run_kalman_filter

HOUR = 360  # samples


def rmse(error: pd.Series) -> float:
    return float(np.sqrt((error**2).mean()))


def filter_error(measurements: pd.DataFrame, truth: pd.DataFrame) -> pd.Series:
    """Error without the first 10 min, in which the filter looks for the start temperature."""
    return (run_kalman_filter(measurements)["temp_return_est"] - truth["temp_return"])[60:]


def test_prediction_matches_hand_calculation():
    # Air takes 1.5 * 1000 = about 1500 W per degree, so 6 kW at a rise of 4 degC, 9 kW are left
    # and warm the rack by 9000 * 10 / 200 000 = 0.45 degC
    inputs = ModelInputs(
        it_heat=np.array([15_000.0]), air_mass_flow=np.array([1.4906]),
        temp_inlet=np.array([22.0]), heat_var=np.array([450.0**2]),
        flow_var=np.array([0.1**2]), inlet_var=np.array([0.2**2]), age=np.array([0]),
    )

    temp, var = predict(26.0, 0.01, inputs, 0, heat_capacitance=200_000)

    # Errors of the heat balance: 450 W, 0.1 * 1006.3 * 4 = 402.5 W, 0.2 * 1500 = 300 W
    balance_var = 450**2 + 402.5**2 + 300**2
    assert temp == pytest.approx(26.45, abs=0.001)
    assert var == pytest.approx(0.925**2 * 0.01 + (10 / 200_000) ** 2 * balance_var, rel=0.001)


def test_correction_matches_hand_calculation():
    # The prediction is as uncertain as the sensor (0.5 degC), so the result is in the middle
    temp, var = correct(30.0, 0.25, reading=31.0)

    assert temp == pytest.approx(30.5)
    assert var == pytest.approx(0.125)


def test_filter_without_noise_and_thermometer_repeats_model_a(truth):
    exact = truth.add_suffix("_meas").rename(columns={"time_s_meas": "time_s"})
    exact.loc[1:, "temp_return_meas"] = np.nan

    estimates = run_kalman_filter(exact)["temp_return_est"]

    assert estimates.to_numpy() == pytest.approx(truth["temp_return"].to_numpy(), abs=1e-6)


def test_filter_is_better_than_sensor(truth, measurements):
    sensor_error = measurements["temp_return_meas"] - truth["temp_return"]

    assert rmse(filter_error(measurements, truth)) < 0.15 * rmse(sensor_error)


def test_filter_works_during_sensor_failure(truth, measurements):
    is_failure = (truth["time_s"] >= FAILURE_START_S) & (truth["time_s"] < FAILURE_END_S)

    assert measurements.loc[is_failure, "temp_return_meas"].isna().all()
    assert filter_error(measurements, truth)[is_failure].abs().max() < 0.5


def test_filter_follows_the_fan_speed_of_the_pi_controller(controlled_truth):
    measurements = add_sensor_faults(controlled_truth)

    assert rmse(filter_error(measurements, controlled_truth)) < 0.08


@pytest.mark.parametrize("case", ["ideal", "controlled", "synchronized"])
def test_filter_knows_how_uncertain_it_is(case, truth, controlled_truth, telemetry):
    true_values = controlled_truth if case == "controlled" else truth
    table = synchronize(telemetry) if case == "synchronized" else add_sensor_faults(true_values)

    state = run_kalman_filter(table)
    true_temp = table[["time_s"]].merge(true_values, how="left")["temp_return"]
    normalized_error = (state["temp_return_est"] - true_temp) / state["temp_return_std"]

    # An honest standard deviation gives 1, too small a one gives more
    assert (normalized_error**2).mean() == pytest.approx(1, abs=0.2)


def test_wrong_first_guess_is_corrected_within_a_minute(truth):
    hot_start = truth.assign(temp_return=truth["temp_return"] + 10 * np.exp(-truth["time_s"] / 133))
    assert abs(hot_start["temp_return"].iloc[0] - START_TEMP) > 9

    state = run_kalman_filter(add_sensor_faults(hot_start))

    error = state["temp_return_est"] - hot_start["temp_return"]
    assert error[6:HOUR].abs().max() < 1


def test_silent_power_meter_does_not_kill_the_filter(truth, measurements):
    broken = silence(measurements, "it_heat_meas", 26, 26.2)

    assert rmse(filter_error(broken, truth)) < 0.1


def test_load_step_during_the_silence_of_the_power_meter_is_seen(truth, measurements):
    # The load jumps by 9 kW at 32 h, without the thermometer the error would be 6 degC
    broken = silence(measurements, "it_heat_meas", 31.8, 33)

    assert filter_error(broken, truth)[32 * HOUR : 33 * HOUR].abs().max() < 2


def test_error_codes_of_the_thermometer_do_not_pull_the_filter(truth, measurements):
    broken = add_error_codes(measurements, share=0.01)

    assert rmse(filter_error(broken, truth)) < 1.1 * rmse(filter_error(measurements, truth))


def test_filter_admits_that_it_does_not_know(measurements):
    # Nobody measures the load or the temperature for an hour, so anything could have happened
    blind = silence(silence(measurements, "it_heat_meas", 36, 37), "temp_return_meas", 36, 37)

    std = run_kalman_filter(blind)["temp_return_std"]

    assert std[36 * HOUR - 1] < 0.1
    assert std[37 * HOUR] > 2


def test_other_rack_parameters_can_be_used():
    truth = simulate_truth(heat_capacitance=300_000, air_mass_flow=1.2)
    measurements = add_sensor_faults(truth)

    state = run_kalman_filter(measurements, heat_capacitance=300_000, air_mass_flow=1.2)

    assert rmse((state["temp_return_est"] - truth["temp_return"])[60:]) < 0.08


def test_inlet_offset_corrects_a_shifted_inlet_sensor(measurements):
    shifted = measurements.assign(temp_inlet_meas=measurements["temp_inlet_meas"] + 0.7)

    corrected = run_kalman_filter(shifted, inlet_offset=-0.7)

    pd.testing.assert_frame_equal(corrected, run_kalman_filter(measurements))


def test_telemetry_with_lost_messages_does_not_break_the_filter(truth, telemetry):
    is_lost = np.random.default_rng(0).random(len(telemetry)) < 0.2
    table = synchronize(telemetry[~is_lost])
    true_temp = table[["time_s"]].merge(truth, how="left")["temp_return"]

    error = run_kalman_filter(table)["temp_return_est"] - true_temp

    assert rmse(error[60:]) < 0.15


def test_measurements_are_not_changed(measurements):
    before = measurements.copy()

    run_kalman_filter(measurements)

    pd.testing.assert_frame_equal(measurements, before)


@pytest.mark.parametrize("sensor", ["fan_speed_meas", "it_heat_meas"])
def test_meter_that_reports_zero_does_not_run_away_with_the_filter(sensor, truth, measurements):
    # A model that believes in 0 air flow would be more than 200 degC too warm after an hour
    broken = report_zero(measurements, sensor, 34, 35)

    assert filter_error(broken, truth).abs().max() < 3
