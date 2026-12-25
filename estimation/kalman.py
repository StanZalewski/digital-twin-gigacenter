"""Kalman filter that estimates the return air temperature of one rack."""
import logging
import math

import numpy as np
import pandas as pd

from data.generate import TEMP_NOISE_STD, add_sensor_faults, simulate_truth
from estimation.inputs import ModelInputs, prepare_inputs
from model.room_dynamics import room_step
from model.steady_state import C_A
from scripts.one_rack_check import AIR_MASS_FLOW, HEAT_CAPACITANCE, STEP

logger = logging.getLogger(__name__)

MEASUREMENT_VAR = TEMP_NOISE_STD**2  # degC^2, r: sensor noise variance
START_TEMP = 26.0   # degC, only a first guess, the first readings correct it
START_VAR = 25.0    # degC^2, the guess can be wrong by about 5 degC
OUTLIER_SIGMAS = 3  # -, a reading further from the prediction is cut to this distance


def predict(
    temp: float, var: float, inputs: ModelInputs, k: int, heat_capacitance: float
) -> tuple[float, float]:
    """Move one step forward with model A and the inputs of row k."""
    flow, temp_inlet = inputs.air_mass_flow[k], inputs.temp_inlet[k]
    decay = 1 - STEP * flow * C_A / heat_capacitance
    # q: errors of all inputs written as errors of the heat balance, in W^2
    balance_var = (
        inputs.heat_var[k]
        + (C_A * (temp - temp_inlet)) ** 2 * inputs.flow_var[k]
        + (C_A * flow) ** 2 * inputs.inlet_var[k]
    )
    temp = room_step(temp, temp_inlet, STEP, inputs.it_heat[k], flow, heat_capacitance)
    return temp, decay**2 * var + (STEP / heat_capacitance) ** 2 * balance_var


def correct(temp: float, var: float, reading: float) -> tuple[float, float]:
    """Move the prediction towards the reading, further when the prediction is uncertain."""
    innovation_var = var + MEASUREMENT_VAR
    limit = OUTLIER_SIGMAS * math.sqrt(innovation_var)
    innovation = min(max(reading - temp, -limit), limit)  # a wild reading cannot pull far
    gain = var / innovation_var
    return temp + gain * innovation, (1 - gain) * var


def run_kalman_filter(
    measurements: pd.DataFrame,
    heat_capacitance: float = HEAT_CAPACITANCE,
    air_mass_flow: float = AIR_MASS_FLOW,
    inlet_offset: float = 0.0,
) -> pd.DataFrame:
    """Estimate the true return temperature from noisy, incomplete measurements.

    Args:
        measurements: Table from the data contract, one rack, one row per step.
        heat_capacitance: C of the rack in J/K.
        air_mass_flow: Flow at the nominal fan speed in kg/s.
        inlet_offset: Correction of the inlet sensor in degC.

    Returns:
        temp_return_est and its standard deviation temp_return_std, in degC.
    """
    inputs = prepare_inputs(measurements, air_mass_flow, inlet_offset)
    temp, var = START_TEMP, START_VAR
    estimates = np.zeros((len(measurements), 2))
    for k, reading in enumerate(measurements["temp_return_meas"]):
        if k > 0:
            temp, var = predict(temp, var, inputs, k - 1, heat_capacitance)
        if not math.isnan(reading):  # without a reading the model works alone
            temp, var = correct(temp, var, reading)
        estimates[k] = temp, math.sqrt(var)
    columns = ["temp_return_est", "temp_return_std"]
    return pd.DataFrame(estimates, columns=columns, index=measurements.index)


def log_error(name: str, error: pd.Series) -> None:
    """Log the RMSE and the largest error, missing values are skipped."""
    rmse = np.sqrt((error**2).mean())
    logger.info("%-16s RMSE %.3f degC, max %.2f degC", name, rmse, error.abs().max())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    truth = simulate_truth()
    measurements = add_sensor_faults(truth)
    exact_model = run_kalman_filter(measurements)
    wrong_model = run_kalman_filter(measurements, heat_capacitance=1.5 * HEAT_CAPACITANCE)

    log_error("Sensor", measurements["temp_return_meas"] - truth["temp_return"])
    log_error("Filter", exact_model["temp_return_est"] - truth["temp_return"])
    log_error("Filter, wrong C", wrong_model["temp_return_est"] - truth["temp_return"])
