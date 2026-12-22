"""Find the heat capacitance C of one rack from noisy measurements."""
import logging

import numpy as np
import pandas as pd

from data.generate import OUTPUT_DIR
from estimation.kalman import START_TEMP, log_error, run_kalman_filter
from model.room_dynamics import euler_loop
from scripts.one_rack_check import AIR_MASS_FLOW, STEP, TEMP_SUPPLY

logger = logging.getLogger(__name__)

SECONDS_PER_DAY = 24 * 3600
C_CANDIDATES = np.arange(100_000, 500_001, 2_000)  # J/K, range from docs/model_A.md
SMOOTHING_WINDOW = 181  # samples, 30 min; without smoothing the heat noise shifts C upwards


def smooth_heat(it_heat: pd.Series) -> list[float]:
    """Remove the noise with a moving median, which keeps the load steps sharp."""
    return it_heat.rolling(SMOOTHING_WINDOW, center=True, min_periods=1).median().tolist()


def model_error(temp_meas: pd.Series, it_heat: list[float], heat_capacitance: float) -> float:
    """RMSE between the measured temperature and the model run with a given C."""
    temp_model = euler_loop(
        START_TEMP, TEMP_SUPPLY, STEP, it_heat, AIR_MASS_FLOW, heat_capacitance
    )
    return float(np.sqrt(((temp_meas - temp_model[:-1]) ** 2).mean()))


def calibrate(measurements: pd.DataFrame) -> float:
    """Return the candidate C with the smallest model error."""
    it_heat = smooth_heat(measurements["it_heat_meas"])
    temp_meas = measurements["temp_return_meas"]
    errors = [model_error(temp_meas, it_heat, c) for c in C_CANDIDATES]
    return float(C_CANDIDATES[np.argmin(errors)])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    measurements = pd.read_csv(OUTPUT_DIR / "measurements.csv")
    temp_true = pd.read_csv(OUTPUT_DIR / "truth.csv")["temp_return"]
    is_day_1 = measurements["time_s"] < SECONDS_PER_DAY

    best_c = calibrate(measurements[is_day_1])
    logger.info("Calibrated C: %.0f J/K", best_c)

    wrong_model = run_kalman_filter(measurements, heat_capacitance=300_000)
    calibrated_model = run_kalman_filter(measurements, heat_capacitance=best_c)
    log_error("Day 2, wrong C", (wrong_model - temp_true)[~is_day_1])
    log_error("Day 2, calibr. C", (calibrated_model - temp_true)[~is_day_1])