"""Detect when the rack stops behaving like the model and find out what has changed."""
import logging

import pandas as pd

from data.drift import DRIFT_START_S, DRIFTED_FLOW, add_flow_drift
from data.generate import FAN_SPEED, add_sensor_faults, simulate_truth
from estimation.calibrate import calibrate, usable_rows
from estimation.inputs import MAX_READING_AGE
from estimation.kalman import log_error, run_kalman_filter
from scripts.one_rack_check import AIR_MASS_FLOW, HEAT_CAPACITANCE

logger = logging.getLogger(__name__)

DRIFT_WINDOW = 180            # samples, 30 min
# A real rack does not follow the model for about 40 min after every load step. In 30 min of data
# this looks like a fault, in 90 min it is a minority and moves the median only a little
ALARM_WINDOW = 540            # samples, 90 min
DRIFT_THRESHOLD = 0.25        # degC, alarm level for the median residual, see docs/false_alarms.md
RECALIBRATION_READINGS = 180  # samples, 30 min of good data are enough to explain an alarm


def typical_residual(
    readings: pd.Series, temp_estimates: pd.Series, window: int = DRIFT_WINDOW
) -> pd.Series:
    """Median difference between the thermometer and the estimate in the last rows.

    The median ignores single wild readings and moves little when a minority of them is wrong.
    There is no result when the thermometer was silent for more than half of the time. A slow
    sensor is not silent between two readings, so the time counts and not the number of readings.
    """
    residual = readings - temp_estimates
    works = readings.ffill(limit=MAX_READING_AGE).notna()
    works_long_enough = works.rolling(window, min_periods=1).sum() >= window // 2
    return residual.rolling(window, min_periods=1).median().where(works_long_enough)


def detect_drift(
    measurements: pd.DataFrame, temp_estimates: pd.Series, checked_s: float = 0.0
) -> float | None:
    """Return the time of the first drift alarm after checked_s in seconds, or None."""
    residual = typical_residual(measurements["temp_return_meas"], temp_estimates, ALARM_WINDOW)
    is_alarm = (residual.abs() > DRIFT_THRESHOLD) & (measurements["time_s"] >= checked_s)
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
    """Air flow at the nominal fan speed according to the flow meter, NaN if it is silent.

    Only rows with both readings count, because the fans can run faster during a gap.
    """
    flow = measurements["air_mass_flow_meas"]
    fan_speed = measurements["fan_speed_meas"].ffill(limit=MAX_READING_AGE)
    has_both = flow.notna() & fan_speed.notna()
    if not has_both.any() or fan_speed[has_both].mean() == 0:
        return float("nan")
    return float(flow[has_both].mean() / fan_speed[has_both].mean() * FAN_SPEED)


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
    new_flow = calibrate(window, HEAT_CAPACITANCE, inlet_offset=0.0).air_mass_flow
    logger.info("Air flow: model %.3f, true %.3f, recalibrated %.3f, flow meter %.3f kg/s",
                AIR_MASS_FLOW, DRIFTED_FLOW, new_flow, metered_flow(window))

    is_after = measurements["time_s"] > window["time_s"].iloc[-1]
    new_model = run_kalman_filter(measurements, air_mass_flow=new_flow)["temp_return_est"]
    log_error("Old model", (old_model - truth["temp_return"])[is_after])
    log_error("Recalibrated", (new_model - truth["temp_return"])[is_after])
