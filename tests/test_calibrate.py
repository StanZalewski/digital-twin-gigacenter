import numpy as np
import pandas as pd
import pytest

from data.faults import add_error_codes, silence
from data.generate import add_sensor_faults, rerun_model, simulate_truth
from estimation.calibrate import SECONDS_PER_DAY, calibrate, smooth

STEP_ROW = 8 * 360  # the load jumps from 6 to 15 kW at 8:00


@pytest.mark.parametrize(("true_c", "true_flow"), [(150_000, 1.3), (300_000, 1.6)])
def test_calibration_finds_values_other_than_the_assumed_ones(true_c, true_flow):
    measurements = add_sensor_faults(simulate_truth(true_c, true_flow))

    fit = calibrate(measurements)

    assert fit.air_mass_flow == pytest.approx(true_flow, rel=0.005)
    assert fit.heat_capacitance == pytest.approx(true_c, rel=3 * fit.heat_capacitance_error)
    assert fit.heat_capacitance_error < 0.05


def test_air_flow_alone_is_found_from_a_short_window_with_a_load_step():
    measurements = add_sensor_faults(simulate_truth(air_mass_flow=1.3))
    is_window = measurements["time_s"].between(31.8 * 3600, 32.3 * 3600)  # 30 min around 8:00

    fit = calibrate(measurements[is_window], heat_capacitance=200_000, inlet_offset=0.0)

    assert fit.air_mass_flow == pytest.approx(1.3, rel=0.02)
    assert (fit.heat_capacitance, fit.heat_capacitance_error) == (200_000, 0)


def test_constant_difference_between_sensors_does_not_spoil_the_calibration(measurements):
    shifted = measurements.assign(temp_inlet_meas=measurements["temp_inlet_meas"] + 0.5)

    fit = calibrate(shifted)

    assert fit.inlet_offset == pytest.approx(-0.5, abs=0.05)
    assert fit.air_mass_flow == pytest.approx(1.4906, rel=0.005)
    assert fit.heat_capacitance == pytest.approx(calibrate(measurements).heat_capacitance, rel=0.01)


def test_given_offset_is_used_and_not_changed(measurements):
    is_window = measurements["time_s"].between(36 * 3600, 36.5 * 3600)
    shifted = measurements.assign(temp_inlet_meas=measurements["temp_inlet_meas"] + 0.5)

    fit = calibrate(shifted[is_window], heat_capacitance=200_000, inlet_offset=-0.5)

    assert fit.inlet_offset == -0.5
    assert fit.air_mass_flow == pytest.approx(1.4906, rel=0.02)


def test_offset_is_found_when_c_and_the_air_flow_are_given(measurements):
    is_window = measurements["time_s"].between(36 * 3600, 36.5 * 3600)
    shifted = measurements.assign(temp_inlet_meas=measurements["temp_inlet_meas"] - 1.0)

    fit = calibrate(shifted[is_window], heat_capacitance=200_000, air_mass_flow=1.4906)

    assert fit.inlet_offset == pytest.approx(1.0, abs=0.2)
    assert (fit.heat_capacitance, fit.air_mass_flow) == (200_000, 1.4906)


def test_offset_stays_small_when_the_rise_never_changes(controlled_truth):
    # The controller holds 32 degC, so an offset and a different air flow look the same
    fit = calibrate(add_sensor_faults(controlled_truth))

    assert abs(fit.inlet_offset) < 1
    assert fit.air_mass_flow == pytest.approx(1.4906, rel=0.1)


def test_steady_temperature_does_not_show_c(truth):
    steady_truth = truth.assign(it_heat=15_000, temp_return=32.0)

    fit = calibrate(add_sensor_faults(steady_truth))

    assert fit.heat_capacitance_error > 0.2


def test_load_step_that_nobody_measured_is_not_used(measurements):
    # The step at 20:00 is the only one seen by the thermometer on day 1
    day_1 = measurements[measurements["time_s"] < SECONDS_PER_DAY]

    fit = calibrate(silence(day_1, "it_heat_meas", 19.8, 21))

    assert fit.heat_capacitance_error > 0.2
    assert fit.air_mass_flow == pytest.approx(1.4906, rel=0.005)


def test_error_codes_do_not_change_the_calibration(measurements):
    clean = calibrate(measurements)
    broken = calibrate(add_error_codes(measurements, share=0.01))

    assert broken.heat_capacitance == pytest.approx(clean.heat_capacitance, rel=0.03)
    assert broken.air_mass_flow == pytest.approx(clean.air_mass_flow, rel=0.003)


def test_smoothing_keeps_the_load_step_sharp(measurements):
    smoothed = smooth(measurements["it_heat_meas"])

    assert smoothed[STEP_ROW - 60 : STEP_ROW - 1].to_numpy() == pytest.approx(6_000, rel=0.03)
    assert smoothed[STEP_ROW : STEP_ROW + 60].to_numpy() == pytest.approx(15_000, rel=0.03)


def test_too_few_readings_are_rejected(measurements):
    broken = measurements.assign(temp_return_meas=np.nan)

    with pytest.raises(ValueError, match="usable temperature readings"):
        calibrate(broken)


def test_smoothing_does_not_move_a_load_step_into_a_gap():
    # One reading every 3 rows, the step from 15 to 6 kW is first measured in row 150
    levels = np.repeat([15_000.0, 6_000.0], 150)
    values = pd.Series(np.where(np.arange(300) % 3 == 0, levels, np.nan))

    smoothed = smooth(values)

    assert smoothed[147] == 15_000
    assert smoothed[148:149].isna().all()
    assert smoothed[150] == 6_000


def test_load_that_changes_every_5_minutes_does_not_spoil_c(truth):
    levels = np.random.default_rng(1).uniform(6_000, 15_000, len(truth) // 30)
    busy_truth = rerun_model(truth.assign(it_heat=np.repeat(levels, 30)))
    day_1 = add_sensor_faults(busy_truth)[: SECONDS_PER_DAY // 10]

    fit = calibrate(day_1)

    assert fit.heat_capacitance == pytest.approx(200_000, rel=0.03)
    assert fit.air_mass_flow == pytest.approx(1.4906, rel=0.01)
