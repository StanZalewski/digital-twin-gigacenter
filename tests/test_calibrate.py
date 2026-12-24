import numpy as np
import pandas as pd
import pytest

from data.faults import add_error_codes, silence
from data.generate import add_sensor_faults, simulate_truth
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

    fit = calibrate(measurements[is_window], heat_capacitance=200_000)

    assert fit.air_mass_flow == pytest.approx(1.3, rel=0.02)
    assert fit.heat_capacitance == 200_000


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
