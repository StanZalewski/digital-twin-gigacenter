"""Digital state: temperature estimate plus a log of every model version used."""
import logging
from dataclasses import asdict, dataclass, replace

import pandas as pd

from data.drift import add_flow_drift
from data.generate import OUTPUT_DIR, add_sensor_faults, simulate_truth
from estimation.calibrate import SECONDS_PER_DAY, calibrate
from estimation.drift import collect_window, detect_drift, is_flow_change, metered_flow
from estimation.kalman import log_error, run_kalman_filter
from scripts.one_rack_check import AIR_MASS_FLOW, HEAT_CAPACITANCE, STEP

logger = logging.getLogger(__name__)

MAX_C_ERROR = 0.10  # -, a less certain C is not used


@dataclass(frozen=True)
class ModelVersion:
    """Model parameters and the moment from which they are used."""

    version: int
    valid_from_s: float
    heat_capacitance: float  # J/K
    air_mass_flow: float     # kg/s, at the nominal fan speed
    uses_thermometer: bool   # False = it does not fit the other sensors, the model works alone
    reason: str


def calibrate_first_day(day_1: pd.DataFrame) -> ModelVersion:
    """Replace the assumed C and air flow with values found on day 1."""
    fit = calibrate(day_1)
    reason = f"C (+-{fit.heat_capacitance_error:.0%}) and air flow calibrated on day 1"
    if fit.heat_capacitance_error > MAX_C_ERROR:
        fit = calibrate(day_1, HEAT_CAPACITANCE)
        reason = "air flow calibrated on day 1, load too constant to find C"
    return ModelVersion(
        2, float(SECONDS_PER_DAY), fit.heat_capacitance, fit.air_mass_flow, True, reason
    )


def explain_alarm(
    window: pd.DataFrame, alarm_s: float, old: ModelVersion, meter_scale: float
) -> ModelVersion:
    """Decide from the data after an alarm what has changed: the air flow or the thermometer.

    One heat balance cannot show which sensor is wrong, so we assume that it is the
    thermometer and not the power meter or the supply air sensor.
    """
    alarm = f"alarm at {alarm_s / 3600:.2f} h"
    valid_from_s = float(window["time_s"].iloc[-1] + STEP)
    new = replace(old, version=old.version + 1, valid_from_s=valid_from_s)
    new_flow = calibrate(window, old.heat_capacitance).air_mass_flow
    if is_flow_change(old.air_mass_flow, new_flow, meter_scale * metered_flow(window)):
        return replace(new, air_mass_flow=new_flow, reason=f"air flow changed, {alarm}")
    reason = f"thermometer does not fit the other sensors, {alarm}"
    return replace(new, uses_thermometer=False, reason=reason)


def run_versions(measurements: pd.DataFrame, versions: list[ModelVersion]) -> pd.DataFrame:
    """Return the digital state: every row is estimated with the version valid at that time."""
    time_s = measurements["time_s"]
    state = measurements[["time_s", "rack_id"]].copy()
    trusted = measurements.copy()
    for model in versions:
        is_valid = time_s >= model.valid_from_s
        if not model.uses_thermometer:
            trusted["temp_return_meas"] = trusted["temp_return_meas"].mask(is_valid)
        estimates = run_kalman_filter(trusted, model.heat_capacitance, model.air_mass_flow)
        state.loc[is_valid, estimates.columns] = estimates[is_valid]
        state.loc[is_valid, "model_version"] = model.version
    return state.astype({"model_version": int})


def run_digital_state(measurements: pd.DataFrame) -> tuple[pd.DataFrame, list[ModelVersion]]:
    """Estimate the temperature, calibrate after day 1 and react to every drift alarm.

    Drift is checked from day 2, because day 1 is used for the calibration.
    """
    time_s = measurements["time_s"]
    day_1 = measurements[time_s < SECONDS_PER_DAY]
    versions = [
        ModelVersion(1, 0.0, HEAT_CAPACITANCE, AIR_MASS_FLOW, True, "initial assumptions"),
        calibrate_first_day(day_1),
    ]
    # Only changes of the flow meter count, so its constant error does not matter
    meter_scale = versions[-1].air_mass_flow / metered_flow(day_1)

    while True:
        state = run_versions(measurements, versions)
        if not versions[-1].uses_thermometer:
            return state, versions
        is_checked = time_s >= versions[-1].valid_from_s
        alarm_s = detect_drift(measurements[is_checked], state["temp_return_est"][is_checked])
        window = None if alarm_s is None else collect_window(measurements, alarm_s)
        if window is None:
            return state, versions
        versions.append(explain_alarm(window, alarm_s, versions[-1], meter_scale))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    truth = add_flow_drift(simulate_truth())
    measurements = add_sensor_faults(truth)
    state, versions = run_digital_state(measurements)

    version_table = pd.DataFrame([asdict(version) for version in versions])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    version_table.to_csv(OUTPUT_DIR / "model_versions.csv", index=False)
    state.to_csv(OUTPUT_DIR / "digital_state.csv", index=False)
    logger.info("%s", version_table.to_string(index=False))

    fixed_model = run_kalman_filter(measurements)["temp_return_est"]
    log_error("Fixed model", fixed_model - truth["temp_return"])
    log_error("Digital state", state["temp_return_est"] - truth["temp_return"])
