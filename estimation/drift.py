"""Detect when the rack stops behaving like the model and find out what has changed."""
import logging

import numpy as np
import pandas as pd

from data.drift import DRIFT_START_S, DRIFTED_FLOW, add_flow_drift
from data.generate import FAN_SPEED, add_sensor_faults, simulate_truth
from estimation.calibrate import calibrate, usable_rows
from estimation.kalman import log_error, run_kalman_filter
from scripts.one_rack_check import AIR_MASS_FLOW, HEAT_CAPACITANCE

logger = logging.getLogger(__name__)

DRIFT_WINDOW = 180            # samples, 30 min
MIN_READINGS = 90             # samples, no alarm if the sensor was silent for longer
DRIFT_THRESHOLD = 0.3         # degC, alarm level for the median residual
RECALIBRATION_READINGS = 180  # samples, 30 min of good data are enough to explain an alarm


def detect_drift(measurements: pd.DataFrame, temp_estimates: pd.Series) -> float | None:
    """Return the time of the first drift alarm in seconds, or None.

    The median ignores single wild readings and short transients after a load step.
    """
    residual = measurements["temp_return_meas"] - temp_estimates
    typical_residual = residual.rolling(DRIFT_WINDOW, min_periods=MIN_READINGS).median()
    is_alarm = typical_residual.abs() > DRIFT_THRESHOLD
    if not is_alarm.any():
        return None
    return float(measurements.loc[is_alarm, "time_s"].iloc[0])


def collect_window(measurements: pd.DataFrame, alarm_s: float) -> pd.DataFrame | None:
    """Return the data from the alarm until enough usable readings came, None if they never do."""
    is_after = measurements["time_s"] >= alarm_s
    n_usable = (is_after & usable_rows(measurements)).cumsum()
    if n_usable.iloc[-1] < RECALIBRATION_READINGS:
        return None
    is_needed = n_usable.shift(fill_value=0) < RECALIBRATION_READINGS
    return measurements[is_after & is_needed]


def metered_flow(measurements: pd.DataFrame) -> float:
    """Air flow at the nominal fan speed according to the flow meter."""
    mean = measurements[["air_mass_flow_meas", "fan_speed_meas"]].mean()
    return float(mean["air_mass_flow_meas"] / mean["fan_speed_meas"] * FAN_SPEED)


def is_flow_change(old_flow: float, new_flow: float, metered: float) -> bool:
    """Ask the flow meter who is right: the old air flow or the new one.

    The new flow is calculated from the temperature, so a wrong thermometer gives a wrong
    flow, but it cannot fool the flow meter. Without a meter the thermometer is trusted.
    """
    if np.isnan(metered):
        return True
    return abs(new_flow - metered) < abs(old_flow - metered)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    truth = add_flow_drift(simulate_truth())
    measurements = add_sensor_faults(truth)

    old_model = run_kalman_filter(measurements)["temp_return_est"]
    alarm_s = detect_drift(measurements, old_model)
    if alarm_s is None:
        raise SystemExit("No drift detected")
    logger.info("Drift starts: %.2f h, alarm: %.2f h", DRIFT_START_S / 3600, alarm_s / 3600)

    window = collect_window(measurements, alarm_s)
    if window is None:
        raise SystemExit("Not enough data after the alarm")
    new_flow = calibrate(window, HEAT_CAPACITANCE).air_mass_flow
    logger.info("Air flow: model %.3f, true %.3f, recalibrated %.3f, flow meter %.3f kg/s",
                AIR_MASS_FLOW, DRIFTED_FLOW, new_flow, metered_flow(window))

    is_after = measurements["time_s"] > window["time_s"].iloc[-1]
    new_model = run_kalman_filter(measurements, air_mass_flow=new_flow)["temp_return_est"]
    log_error("Old model", (old_model - truth["temp_return"])[is_after])
    log_error("Recalibrated", (new_model - truth["temp_return"])[is_after])
