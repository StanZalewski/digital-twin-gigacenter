"""Find C, the air flow and the sensor offset of one rack from noisy measurements."""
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
MAX_MISFIT = 1.2        # -, above that the smoothed inputs do not explain the temperature
MEDIAN_TO_STD = 1.4826  # -, median distance to standard deviation for normal noise
OFFSET_STD = 0.5        # degC, assumption: typical difference between two good air sensors

# Fitted values: start temperature, air flow, inlet offset, C. Flow and C are divided by the
# assumptions, so all of them have a similar size, and searched from 0.2 to 4 times the assumption
UNITS = np.array([1.0, AIR_MASS_FLOW, 1.0, HEAT_CAPACITANCE])
LOWER_LIMITS = np.array([-np.inf, 0.2, -np.inf, 0.2])
UPPER_LIMITS = np.array([np.inf, 4.0, np.inf, 4.0])


@dataclass(frozen=True)
class Calibration:
    """Parameters for which model A follows the measured temperature best."""

    heat_capacitance: float        # J/K
    air_mass_flow: float           # kg/s, at the nominal fan speed
    inlet_offset: float            # degC, added to the inlet sensor to agree with the thermometer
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
    rows = zip(inputs.temp_inlet, inputs.it_heat, flow_scale * inputs.air_mass_flow)
    for k, (temp_inlet, it_heat, flow) in enumerate(rows):
        temps[k] = temp
        temp = room_step(temp, temp_inlet, STEP, it_heat, flow, heat_capacitance)
    return temps


def usable_rows(measurements: pd.DataFrame) -> np.ndarray:
    """Rows with a temperature reading and with inputs that were known for the last 10 min."""
    is_unknown = pd.Series(prepare_inputs(measurements, AIR_MASS_FLOW).age > MAX_READING_AGE)
    was_unknown = is_unknown.rolling(RECOVERY_STEPS, min_periods=1).max() > 0
    return measurements["temp_return_meas"].notna().to_numpy() & ~was_unknown.to_numpy()


def fill_unknown(values: np.ndarray, guess: np.ndarray) -> np.ndarray:
    """Return a copy of values with the guess in place of NaN."""
    filled = values.copy()
    filled[np.isnan(values)] = guess
    return filled


def fit_model(
    measurements: pd.DataFrame, given: np.ndarray, is_usable: np.ndarray
) -> tuple[Calibration, float]:
    """Fit the values that are NaN in given, in UNITS.

    Returns:
        The calibration and its misfit: typical distance between the model and the thermometer,
        divided by the noise of the thermometer, so 1 means that the model explains everything.
    """
    inputs = prepare_inputs(measurements, AIR_MASS_FLOW)
    readings = measurements["temp_return_meas"].to_numpy()[is_usable]
    is_unknown = np.isnan(given)

    def residuals(guess: np.ndarray) -> np.ndarray:
        temp_start, flow_scale, offset, c_scale = fill_unknown(given, guess)
        temp_model = simulate_rack(inputs, c_scale * HEAT_CAPACITANCE, flow_scale, temp_start)
        # Inlet air warmer by 1 degC makes the rack warmer by 1 degC, so the offset is just added
        distance = (temp_model[is_usable] + offset - readings) / TEMP_NOISE_STD
        return np.append(distance, offset / OFFSET_STD)  # a large offset needs a good reason

    first_guess = np.array([np.median(readings[:5]), 1.0, 0.0, 1.0])
    fit = least_squares(  # soft_l1: a wild reading counts less than with squares
        residuals, x0=first_guess[is_unknown], loss="soft_l1",
        bounds=(LOWER_LIMITS[is_unknown], UPPER_LIMITS[is_unknown]),
    )
    _, flow, offset, c_value = (fill_unknown(given, fit.x) * UNITS).tolist()
    # The less a value changes the temperature, the smaller its information, C is the last one
    information = fit.jac.T @ fit.jac + 1e-9 * np.eye(len(fit.x))  # never singular
    c_error = np.sqrt(np.linalg.inv(information)[-1, -1]) / fit.x[-1]
    calibration = Calibration(c_value, flow, offset, float(c_error) if is_unknown[-1] else 0.0)
    return calibration, float(MEDIAN_TO_STD * np.median(np.abs(residuals(fit.x))))


def calibrate(
    measurements: pd.DataFrame,
    heat_capacitance: float | None = None,
    air_mass_flow: float | None = None,
    inlet_offset: float | None = None,
) -> Calibration:
    """Find the values that are not given, so that model A follows the measured temperature.

    The fit starts from the assumptions of model A and turns the values until the simulated
    temperature fits the thermometer. The start temperature is not known, so it is fitted
    too. C and the offset show only when the load changes: when it is steady,
    heat_capacitance_error is large and they must not be used.

    Raises:
        ValueError: If there are not enough usable readings.
    """
    is_usable = usable_rows(measurements)
    if is_usable.sum() < MIN_USABLE_ROWS:
        raise ValueError(f"Need at least {MIN_USABLE_ROWS} usable temperature readings")
    given = np.array([None, air_mass_flow, inlet_offset, heat_capacitance], dtype=float) / UNITS

    smoothed = measurements.assign(
        it_heat_meas=smooth(measurements["it_heat_meas"]),
        temp_inlet_meas=smooth(measurements["temp_inlet_meas"]),
    )
    calibration, misfit = fit_model(smoothed, given, is_usable)
    if misfit > MAX_MISFIT:  # the load changes so often that smoothing has flattened it
        raw_calibration, raw_misfit = fit_model(measurements, given, is_usable)
        if raw_misfit < misfit:
            return raw_calibration
    return calibration


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    truth = simulate_truth()
    measurements = add_sensor_faults(truth)
    is_day_1 = measurements["time_s"] < SECONDS_PER_DAY

    fit = calibrate(measurements[is_day_1])
    logger.info("Calibrated C: %.0f J/K +- %.0f %%, air flow: %.3f kg/s, inlet offset: %.2f degC",
                fit.heat_capacitance, 100 * fit.heat_capacitance_error, fit.air_mass_flow,
                fit.inlet_offset)

    wrong_model = run_kalman_filter(measurements, heat_capacitance=300_000)
    calibrated = run_kalman_filter(
        measurements, fit.heat_capacitance, fit.air_mass_flow, fit.inlet_offset
    )
    day_2 = ~is_day_1
    log_error("Day 2, wrong C", (wrong_model["temp_return_est"] - truth["temp_return"])[day_2])
    log_error("Day 2, calibr. C", (calibrated["temp_return_est"] - truth["temp_return"])[day_2])
