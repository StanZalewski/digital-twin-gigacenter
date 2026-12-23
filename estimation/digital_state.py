"""Digital state: temperature estimate plus a log of every model version used."""
import logging
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from data.drift import add_flow_drift
from data.generate import OUTPUT_DIR, add_sensor_faults, simulate_truth
from estimation.calibrate import SECONDS_PER_DAY, calibrate
from estimation.drift import RECALIBRATION_S, calibrate_air_flow, detect_drift
from estimation.kalman import log_error, run_kalman_filter
from scripts.one_rack_check import AIR_MASS_FLOW, HEAT_CAPACITANCE

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelVersion:
    """Model parameters and the moment from which they are used."""

    version: int
    valid_from_s: float
    heat_capacitance: float  # J/K
    air_mass_flow: float     # kg/s
    reason: str


def run_digital_state(measurements: pd.DataFrame) -> tuple[np.ndarray, list[ModelVersion]]:
    """Estimate the temperature, calibrate after day 1 and after every drift alarm.

    Drift is checked from day 2, because day 1 is used to calibrate C.
    """
    time_s = measurements["time_s"].to_numpy()
    versions = [ModelVersion(1, 0.0, HEAT_CAPACITANCE, AIR_MASS_FLOW, "initial assumptions")]
    estimates = run_kalman_filter(measurements)

    def switch_model(valid_from_s: float, heat_cap: float, air_flow: float, reason: str) -> None:
        versions.append(
            ModelVersion(len(versions) + 1, valid_from_s, heat_cap, air_flow, reason)
        )
        is_new = time_s >= valid_from_s
        estimates[is_new] = run_kalman_filter(measurements, heat_cap, air_flow)[is_new]

    start_s = float(SECONDS_PER_DAY)
    heat_capacitance = calibrate(measurements[time_s < start_s])
    switch_model(start_s, heat_capacitance, AIR_MASS_FLOW, "C calibrated on day 1")

    while True:
        is_checked = time_s >= start_s
        alarm_s = detect_drift(measurements[is_checked], estimates[is_checked])
        if alarm_s is None or alarm_s + RECALIBRATION_S > time_s[-1]:
            return estimates, versions
        start_s = alarm_s + RECALIBRATION_S
        window = measurements[(time_s >= alarm_s) & (time_s < start_s)]
        switch_model(
            start_s, heat_capacitance, calibrate_air_flow(window),
            f"drift alarm at {alarm_s / 3600:.2f} h",
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    truth = add_flow_drift(simulate_truth())
    measurements = add_sensor_faults(truth)
    estimates, versions = run_digital_state(measurements)

    version_table = pd.DataFrame([asdict(version) for version in versions])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    version_table.to_csv(OUTPUT_DIR / "model_versions.csv", index=False)
    logger.info("%s", version_table.to_string(index=False))

    fixed_model = run_kalman_filter(measurements)
    log_error("Fixed model", fixed_model - truth["temp_return"])
    log_error("Digital state", estimates - truth["temp_return"])
