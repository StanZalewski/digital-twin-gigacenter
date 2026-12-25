"""Break two things in the same rack and check what the twin says and how wrong it is."""
import argparse
import logging
from itertools import combinations, permutations
from multiprocessing import Pool

import numpy as np
import pandas as pd

from data.faults import shift
from data.mismatch import ALL_EFFECTS
from estimation.digital_state import run_digital_state
from scripts.evaluate import CLOGGED, EVALUATION_DIR, HEALTHY, make_run

logger = logging.getLogger(__name__)

FIRST_SEED = 9000
SECOND_AFTER_H = 4.0  # h, the twin has answered the first alarm by then
# Name: (column, size of the error, name of the cause in the log)
SENSORS = {
    "thermometer": ("temp_return_meas", 1.0, "thermometer is"),
    "power meter": ("it_heat_meas", 1500.0, "power meter is"),
    "inlet sensor": ("temp_inlet_meas", 1.0, "inlet sensor is"),
}
FAULTS = [CLOGGED, *SENSORS]
KEYS = ["gap_h", "first", "second", "second_sign"]
ANSWERS = ["one cause", "wrong cause", "cannot tell", "both causes", "no alarm"]


def cause_of(fault: str) -> str:
    """Return how the log of the twin names this fault."""
    return "air flow" if fault == CLOGGED else SENSORS[fault][2]


def judge_two(first: str, second: str, reasons: list[str]) -> str:
    """Say how much of the truth the log contains."""
    named = [reason for reason in reasons
             if not reason.startswith(("cannot tell", "thermometer fits again"))]
    true_causes = cause_of(first), cause_of(second)
    if any(not reason.startswith(true_causes) for reason in named):
        return "wrong cause"
    n_found = sum(any(reason.startswith(cause) for reason in named) for cause in true_causes)
    if n_found == 0:
        return "cannot tell" if reasons else "no alarm"
    return "both causes" if n_found == 2 else "one cause"


def break_two(
    first: str, second: str, second_sign: int, gap_h: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, float, float]:
    """Return the truth, the measurements and the hours of both faults.

    The first sensor reads too much, the second one too much (sign 1) or too little (sign -1).
    """
    is_clogged = CLOGGED in (first, second)
    truth, measurements, clog_h = make_run(CLOGGED if is_clogged else HEALTHY, ALL_EFFECTS, seed)
    first_h = clog_h - gap_h if second == CLOGGED else clog_h
    for fault, sign, start_h in ((first, 1, first_h), (second, second_sign, first_h + gap_h)):
        if fault != CLOGGED:
            column, size, _ = SENSORS[fault]
            measurements = shift(measurements, column, sign * size, start_h)
    return truth, measurements, first_h, first_h + gap_h


def run_two(job: tuple[str, str, int, float, int]) -> dict:
    """Return the error, the margin and the answer of the twin for one rack."""
    first, second, second_sign, gap_h, seed = job
    truth, measurements, first_h, second_h = break_two(*job)
    state, versions = run_digital_state(measurements)
    is_after = truth["time_s"] >= second_h * 3600
    error = (state["temp_return_est"] - truth["temp_return"])[is_after]
    is_covered = error.abs() <= 2 * state["temp_return_std"][is_after]
    reasons = [v.reason for v in versions[2:] if v.valid_from_s >= first_h * 3600]
    return {"gap_h": gap_h, "first": first, "second": second, "second_sign": second_sign,
            "seed": seed, "rmse": float(np.sqrt((error**2).mean())),
            "covered": float(is_covered.mean()), "answer": judge_two(first, second, reasons)}


def list_jobs(n_seeds: int) -> list[tuple[str, str, int, float, int]]:
    """Return every pair of faults at the same time, and one after the other in both orders."""
    pairs = [(first, second, 0.0) for first, second in combinations(FAULTS, 2)]
    pairs += [(first, second, SECOND_AFTER_H) for first, second in permutations(FAULTS, 2)]
    return [(first, second, sign, gap_h, seed) for first, second, gap_h in pairs
            for sign in ((1,) if second == CLOGGED else (1, -1))
            for seed in range(FIRST_SEED, FIRST_SEED + n_seeds)]


def summarize_two(runs: pd.DataFrame) -> pd.DataFrame:
    """Return the mean error, the mean share within the margin and the number of every answer."""
    groups = runs.groupby(KEYS, sort=False)
    counts = groups["answer"].value_counts().unstack(fill_value=0)
    counts = counts.reindex(columns=ANSWERS, fill_value=0)  # an answer that never came is 0
    return groups[["rmse", "covered"]].mean().join(counts).reset_index()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=30, help="number of random racks")
    jobs = list_jobs(parser.parse_args().seeds)
    logger.info("%d runs", len(jobs))
    with Pool() as pool:
        summary = summarize_two(pd.DataFrame(pool.map(run_two, jobs, chunksize=4)))
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(EVALUATION_DIR / "two_faults.csv", index=False)
    logger.info("%s", summary.round(2).to_string(index=False))
