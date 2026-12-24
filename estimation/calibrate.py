"""Find the heat capacitance C and the air flow of one rack from noisy measurements."""
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from data.generate import TEMP_NOISE_STD, add_sensor_faults, simulate_truth
from estimation.inputs import MAX_READING_AGE, ModelInputs, prepare_inputs
from estimation.kalman import log_error, run_kalman_filter
from model.room_dynamics import room_step
from scripts.one_rack_check import AIR_MASS_FLOW, HEAT_CAPACITANCE, STEP

logger = logging.getLogger(__name__)

SECONDS_PER_DAY = 24 * 3600
SMOOTHING_WINDOW = 91   # samples, 15 min; without smoothing the input noise shifts C upwards
MIN_SAMPLES = 10        # samples, fewer give no reliable mean and variance
MIN_USABLE_ROWS = 30    # samples, 5 min, fewer temperature readings are not enough to fit
RECOVERY_STEPS = 60     # samples, 10 min, the effect of an unknown load is gone after that
MIN_SCALE, MAX_SCALE = 0.2, 4.0  # -, searched range relative to the assumed C and air flow


@dataclass(frozen=True)
class Calibration:
    """Parameters for which model A follows the measured temperature best."""

    heat_capacitance: float        # J/K
    air_mass_flow: float           # kg/s, at the nominal fan speed
    heat_capacitance_error: float  # -, relative standard deviation of C, 0 if C was given


def smooth(values: pd.Series) -> pd.Series:
    """Remove the noise but keep the load steps sharp (Kuwahara filter).

    Every reading gets the mean of the 15 min before or after it, whichever is calmer,
    so no window mixes the two sides of a load step. Rows without a reading stay NaN,
    because a load step must not move to a row where nobody has measured it yet.
    """
    before = values.rolling(SMOOTHING_WINDOW, min_periods=MIN_SAMPLES)
    after = values[::-1].rolling(SMOOTHING_WINDOW, min_periods=MIN_SAMPLES)
    is_calmer_before = before.var().fillna(np.inf) <= after.var()[::-1].fillna(np.inf)
    return before.mean().where(is_calmer_before, after.mean()[::-1]).where(values.notna())


def simulate_rack(
    inputs: ModelInputs, heat_capacitance: float, flow_scale: float, temp_start: float
) -> np.ndarray:
    """Run model A alone, without any correction from the thermometer."""
    temps = np.zeros(len(inputs.it_heat))
    temp = temp_start
    rows = zip(inputs.temp_supply, inputs.it_heat, flow_scale * inputs.air_mass_flow)
    for k, (temp_supply, it_heat, flow) in enumerate(rows):
        temps[k] = temp
        temp = room_step(temp, temp_supply, STEP, it_heat, flow, heat_capacitance)
    return temps


def usable_rows(measurements: pd.DataFrame) -> np.ndarray:
    """Rows with a temperature reading and with inputs that were known for the last 10 min."""
    is_unknown = pd.Series(prepare_inputs(measurements, AIR_MASS_FLOW).age > MAX_READING_AGE)
    was_unknown = is_unknown.rolling(RECOVERY_STEPS, min_periods=1).max() > 0
    return measurements["temp_return_meas"].notna().to_numpy() & ~was_unknown.to_numpy()


def calibrate(measurements: pd.DataFrame, heat_capacitance: float | None = None) -> Calibration:
    """Return C and the air flow that fit best, or only the air flow if C is given.

    The fit starts from the assumptions of model A and turns the values until the simulated
    temperature follows the thermometer. The start temperature is not known, so it is fitted
    too. C shows only when the temperature changes: when it is steady,
    heat_capacitance_error is large and C must not be used.
    """
    smoothed = measurements.assign(
        it_heat_meas=smooth(measurements["it_heat_meas"]),
        temp_supply_meas=smooth(measurements["temp_supply_meas"]),
    )
    inputs = prepare_inputs(smoothed, AIR_MASS_FLOW)
    is_usable = usable_rows(measurements)
    if is_usable.sum() < MIN_USABLE_ROWS:
        raise ValueError(f"Need at least {MIN_USABLE_ROWS} usable temperature readings")
    readings = measurements["temp_return_meas"].to_numpy()[is_usable]

    is_c_given = heat_capacitance is not None

    def residuals(guess: np.ndarray) -> np.ndarray:
        temp_start, flow_scale = guess[:2]
        c_value = heat_capacitance if is_c_given else guess[2] * HEAT_CAPACITANCE
        temp_model = simulate_rack(inputs, c_value, flow_scale, temp_start)
        return (temp_model[is_usable] - readings) / TEMP_NOISE_STD

    n_scales = 1 if is_c_given else 2
    fit = least_squares(  # soft_l1: a wild reading counts less than with squares
        residuals, x0=[np.median(readings[:5])] + n_scales * [1.0], loss="soft_l1",
        bounds=([-np.inf] + n_scales * [MIN_SCALE], [np.inf] + n_scales * [MAX_SCALE]),
    )
    air_mass_flow = float(fit.x[1] * AIR_MASS_FLOW)
    if is_c_given:
        return Calibration(heat_capacitance, air_mass_flow, 0.0)
    # The less a parameter changes the temperature, the smaller its information
    information = fit.jac.T @ fit.jac + 1e-9 * np.eye(len(fit.x))  # never singular
    c_error = np.sqrt(np.linalg.inv(information)[2, 2]) / fit.x[2]
    return Calibration(float(fit.x[2] * HEAT_CAPACITANCE), air_mass_flow, float(c_error))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    truth = simulate_truth()
    measurements = add_sensor_faults(truth)
    is_day_1 = measurements["time_s"] < SECONDS_PER_DAY

    fit = calibrate(measurements[is_day_1])
    logger.info("Calibrated C: %.0f J/K +- %.0f %%, air flow: %.3f kg/s",
                fit.heat_capacitance, 100 * fit.heat_capacitance_error, fit.air_mass_flow)

    wrong_model = run_kalman_filter(measurements, heat_capacitance=300_000)
    calibrated = run_kalman_filter(measurements, fit.heat_capacitance, fit.air_mass_flow)
    day_2 = ~is_day_1
    log_error("Day 2, wrong C", (wrong_model["temp_return_est"] - truth["temp_return"])[day_2])
    log_error("Day 2, calibr. C", (calibrated["temp_return_est"] - truth["temp_return"])[day_2])
