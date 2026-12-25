"""One rack for 30 days with several faults one after another: what the twin does and when."""
import logging

import numpy as np
import pandas as pd

from data.faults import glitch, silence
from data.generate import OUTPUT_DIR, add_sensor_faults, simulate_truth
from data.mismatch import ALL_EFFECTS, rerun_real_rack
from estimation.digital_state import run_digital_state
from estimation.model_version import ModelVersion
from scripts.one_rack_check import AIR_MASS_FLOW

logger = logging.getLogger(__name__)

LONG_RUN_DIR = OUTPUT_DIR / "long_run"
N_DAYS = 30
SEED = 8000
HEAT_CAPACITANCE = 230_000.0  # J/K, the twin starts with 200 000
FLOW_LOSS = 0.12              # -, air flow lost until the filter is cleaned
# What happens to the rack: name, start and end in h from the start of the run (day 1 is 0 to 24)
CLOGGING = ("filter gets clogged", 4 * 24, 11 * 24 + 10)
SENSOR_FAULTS = [
    ("thermometer +1 degC", 15 * 24 + 10, 17 * 24 + 10),
    ("power meter +1.5 kW", 20 * 24 + 11, 22 * 24 + 11),
    ("thermometer silent", 26 * 24 + 6, 26 * 24 + 18),
]


def make_long_run() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the truth and the measurements of a rack that does not obey the model."""
    truth = simulate_truth(HEAT_CAPACITANCE, AIR_MASS_FLOW, N_DAYS)
    hours = truth["time_s"] / 3600
    _, start_h, end_h = CLOGGING
    loss = FLOW_LOSS * ((hours - start_h) / (end_h - start_h)).clip(lower=0)
    truth["air_mass_flow"] *= 1 - loss.where(hours < end_h, 0.0)  # the filter is cleaned
    truth = rerun_real_rack(truth, ALL_EFFECTS, HEAT_CAPACITANCE)
    measurements = add_sensor_faults(truth.assign(temp_return=truth["temp_sensor"]), SEED)

    (_, wrong_h, repaired_h), (_, power_h, replaced_h), (_, silent_h, back_h) = SENSOR_FAULTS
    measurements = glitch(measurements, "temp_return_meas", 1.0, wrong_h, repaired_h)
    measurements = glitch(measurements, "it_heat_meas", 1500.0, power_h, replaced_h)
    return truth, silence(measurements, "temp_return_meas", silent_h, back_h)


def daily_errors(
    truth: pd.DataFrame, measurements: pd.DataFrame, versions: list[ModelVersion],
    state: pd.DataFrame,
) -> pd.DataFrame:
    """Return the RMSE of every day for the thermometer and the twin, and the covered share."""
    day = (truth["time_s"] // 86_400 + 1).astype(int).rename("day")
    readings = measurements["temp_return_meas"].ffill().bfill()
    error = state["temp_return_est"] - truth["temp_return"]
    changes = pd.Series([int(version.valid_from_s // 86_400) + 1 for version in versions[2:]],
                        dtype=int).value_counts()
    table = pd.DataFrame({
        "thermometer": np.sqrt(((readings - truth["temp_return"]) ** 2).groupby(day).mean()),
        "twin": np.sqrt((error**2).groupby(day).mean()),
        "covered": (error.abs() <= 2 * state["temp_return_std"]).groupby(day).mean(),
    })
    return table.assign(new_versions=changes.reindex(table.index, fill_value=0))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    truth, measurements = make_long_run()
    state, versions = run_digital_state(measurements)
    for name, start_h, end_h in [CLOGGING, *SENSOR_FAULTS]:
        logger.info("day %4.1f to %4.1f: %s", start_h / 24 + 1, end_h / 24 + 1, name)
    for version in versions:
        logger.info("version %2d, day %5.2f: %s", version.version,
                    version.valid_from_s / 86_400 + 1, version.reason)
    days = daily_errors(truth, measurements, versions, state)
    logger.info("%s", days.round(2).to_string())

    LONG_RUN_DIR.mkdir(parents=True, exist_ok=True)
    days.to_csv(LONG_RUN_DIR / "days.csv")
    pd.DataFrame([{"day": version.valid_from_s / 86_400 + 1, "reason": version.reason}
                  for version in versions]).to_csv(LONG_RUN_DIR / "versions.csv", index=False)
