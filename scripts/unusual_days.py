"""Give a healthy rack a day that the calibration has never seen and check what the twin says."""
import argparse
import logging
from multiprocessing import Pool

import numpy as np
import pandas as pd

from data.generate import add_sensor_faults, simulate_truth
from data.mismatch import ALL_EFFECTS, Mismatch, rerun_real_rack
from estimation.digital_state import run_digital_state
from scripts.evaluate import EVALUATION_DIR
from scripts.one_rack_check import RACK_POWER_DAY

logger = logging.getLogger(__name__)

FIRST_SEED = 9100
DAY_3_S = 48 * 3600
WARM_FROM_S = 56 * 3600
JUMP_S = 1800  # s, time between two random loads
GENERATORS = {"same model": Mismatch(), "all three": ALL_EFFECTS}


def scale_load(truth: pd.DataFrame, factor: float) -> pd.DataFrame:
    """Multiply the heat of day 3."""
    is_day_3 = truth["time_s"] >= DAY_3_S
    return truth.assign(it_heat=truth["it_heat"].where(~is_day_3, factor * truth["it_heat"]))


def random_load(truth: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Give day 3 another load every 30 min, between 30 and 110 % of the normal day load."""
    block = (truth["time_s"] // JUMP_S).astype(int)
    share = np.random.default_rng([seed, 10]).uniform(0.3, 1.1, block.max() + 1)
    is_day_3 = truth["time_s"] >= DAY_3_S
    return truth.assign(it_heat=truth["it_heat"].where(~is_day_3, RACK_POWER_DAY * share[block]))


def warm_supply(truth: pd.DataFrame) -> pd.DataFrame:
    """Make the supply air 3 degC warmer from 8 h of day 3 on."""
    rise = 3.0 * (truth["time_s"] >= WARM_FROM_S)
    return truth.assign(temp_inlet=truth["temp_inlet"] + rise,
                        temp_supply=truth["temp_supply"] + rise)


DAYS = {
    "30 % of the usual load": lambda truth, seed: scale_load(truth, 0.3),
    "130 % of the usual load": lambda truth, seed: scale_load(truth, 1.3),
    "another load every 30 min": random_load,
    "supply air +3 degC": lambda truth, seed: warm_supply(truth),
}


def run_day(job: tuple[str, str, int]) -> dict:
    """Return the error, the margin and the answer of the twin on day 3 of one healthy rack."""
    generator, day, seed = job
    rng = np.random.default_rng([seed, 9])
    heat_capacitance, air_flow = rng.uniform(150_000, 300_000), rng.uniform(1.3, 1.6)
    truth = DAYS[day](simulate_truth(heat_capacitance, air_flow, 3), seed)
    truth = rerun_real_rack(truth, GENERATORS[generator], heat_capacitance)
    measurements = add_sensor_faults(truth.assign(temp_return=truth["temp_sensor"]), seed)
    state, versions = run_digital_state(measurements)
    is_day_3 = truth["time_s"] >= DAY_3_S
    error = (state["temp_return_est"] - truth["temp_return"])[is_day_3]
    answers = [v for v in versions[2:]
               if v.valid_from_s >= DAY_3_S and not v.reason.startswith("thermometer fits again")]
    return {"generator": generator, "day": day, "seed": seed,
            "rmse": float(np.sqrt((error**2).mean())),
            "covered": float((error.abs() <= 2 * state["temp_return_std"][is_day_3]).mean()),
            "alarm": bool(answers), "wrong_cause": any(v.knows_cause for v in answers)}


def summarize_days(runs: pd.DataFrame) -> pd.DataFrame:
    """Return the mean error and margin and the number of racks with an alarm."""
    return runs.groupby(["generator", "day"], sort=False).agg(
        racks=("seed", "size"), rmse=("rmse", "mean"), covered=("covered", "mean"),
        alarms=("alarm", "sum"), wrong_cause=("wrong_cause", "sum"),
    ).round(4).reset_index()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=30, help="number of random racks")
    n_seeds = parser.parse_args().seeds
    if n_seeds < 1:
        parser.error("need at least 1 rack")
    jobs = [(generator, day, seed) for generator in GENERATORS for day in DAYS
            for seed in range(FIRST_SEED, FIRST_SEED + n_seeds)]
    logger.info("%d runs", len(jobs))
    with Pool() as pool:
        summary = summarize_days(pd.DataFrame(pool.map(run_day, jobs, chunksize=4)))
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(EVALUATION_DIR / "unusual_days.csv", index=False)
    logger.info("%s", summary.to_string(index=False))
