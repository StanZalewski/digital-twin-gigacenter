"""Kalman filter that estimates the return air temperature of one rack."""
import logging

import numpy as np
import pandas as pd

from data.generate import OUTPUT_DIR, TEMP_NOISE_STD
from model.steady_state import C_A
from scripts.one_rack_check import AIR_MASS_FLOW, HEAT_CAPACITANCE, STEP, TEMP_SUPPLY

logger = logging.getLogger(__name__)

MEASUREMENT_VAR = TEMP_NOISE_STD**2  # degC^2, r: sensor noise variance
PROCESS_VAR = 0.0005                 # degC^2, q: effect of 3 % IT heat noise at 15 kW
START_TEMP = 26.0                    # degC, expected night temperature
START_VAR = 0.04                     # degC^2, start is known to about 0.2 degC


def run_kalman_filter(
    measurements: pd.DataFrame,
    heat_capacitance: float = HEAT_CAPACITANCE,
    air_mass_flow: float = AIR_MASS_FLOW,
) -> np.ndarray:
    """Estimate the true return temperature from noisy, incomplete measurements."""
    decay = 1 - STEP * air_mass_flow * C_A / heat_capacitance
    heat_gain = STEP / heat_capacitance
    it_heat = measurements["it_heat_meas"].to_numpy()
    temp_meas = measurements["temp_return_meas"].to_numpy()

    temp, var = START_TEMP, START_VAR
    estimates = np.zeros(len(measurements))
    for k in range(len(measurements)):
        if k > 0:  # predict: move one step forward with physics
            temp = decay * temp + heat_gain * it_heat[k - 1] + (1 - decay) * TEMP_SUPPLY
            var = decay**2 * var + PROCESS_VAR
        if not np.isnan(temp_meas[k]):  # correct: only when the sensor works
            gain = var / (var + MEASUREMENT_VAR)
            temp = temp + gain * (temp_meas[k] - temp)
            var = (1 - gain) * var
        estimates[k] = temp
    return estimates


def log_error(name: str, error: pd.Series) -> None:
    """Log the RMSE and the largest error, missing values are skipped."""
    rmse = np.sqrt((error**2).mean())
    logger.info("%-16s RMSE %.3f degC, max %.2f degC", name, rmse, error.abs().max())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    temp_true = pd.read_csv(OUTPUT_DIR / "truth.csv")["temp_return"]
    measurements = pd.read_csv(OUTPUT_DIR / "measurements.csv")

    exact_model = run_kalman_filter(measurements)
    wrong_model = run_kalman_filter(measurements, heat_capacitance=1.5 * HEAT_CAPACITANCE)

    log_error("Sensor", measurements["temp_return_meas"] - temp_true)
    log_error("Filter", exact_model - temp_true)
    log_error("Filter, wrong C", wrong_model - temp_true)