"""Detect when the rack stops behaving like the model and recalibrate the air flow."""
import logging

import numpy as np
import pandas as pd

from data.drift import DRIFT_START_S, DRIFTED_FLOW, add_flow_drift
from data.generate import add_sensor_faults, simulate_truth
from estimation.kalman import log_error, run_kalman_filter
from model.steady_state import C_A
from scripts.one_rack_check import AIR_MASS_FLOW, TEMP_SUPPLY

logger = logging.getLogger(__name__)

DRIFT_WINDOW = 180       # samples, 30 min
MIN_READINGS = 90        # samples, no alarm if the sensor was silent for most of the window
DRIFT_THRESHOLD = 0.3    # degC, alarm level for the mean residual
RECALIBRATION_S = 3600   # s, how much data after the alarm is used


def detect_drift(measurements: pd.DataFrame, estimates: np.ndarray) -> float | None:
    """Return the time of the first drift alarm in seconds, or None."""
    residual = measurements["temp_return_meas"] - estimates
    mean_residual = residual.rolling(DRIFT_WINDOW, min_periods=MIN_READINGS).mean()
    is_alarm = mean_residual.abs() > DRIFT_THRESHOLD
    if not is_alarm.any():
        return None
    return float(measurements.loc[is_alarm, "time_s"].iloc[0])


def calibrate_air_flow(measurements: pd.DataFrame) -> float:
    """Air flow from the steady heat balance: heat = flow * C_A * (T_return - T_supply)."""
    temp_rise = measurements["temp_return_meas"].mean() - TEMP_SUPPLY
    return float(measurements["it_heat_meas"].mean() / (C_A * temp_rise))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    truth = add_flow_drift(simulate_truth())
    measurements = add_sensor_faults(truth)
    time_s = measurements["time_s"]

    old_model = run_kalman_filter(measurements)
    alarm_s = detect_drift(measurements, old_model)
    if alarm_s is None:
        raise SystemExit("No drift detected")
    logger.info("Drift starts: %.2f h, alarm: %.2f h", DRIFT_START_S / 3600, alarm_s / 3600)

    ready_s = alarm_s + RECALIBRATION_S
    new_flow = calibrate_air_flow(measurements[(time_s >= alarm_s) & (time_s < ready_s)])
    logger.info("Air flow: model %.3f, true %.3f, recalibrated %.3f kg/s",
                AIR_MASS_FLOW, DRIFTED_FLOW, new_flow)

    is_after = time_s >= ready_s
    new_model = run_kalman_filter(measurements, air_mass_flow=new_flow)
    log_error("Old model", (old_model - truth["temp_return"])[is_after])
    log_error("Recalibrated", (new_model - truth["temp_return"])[is_after])
