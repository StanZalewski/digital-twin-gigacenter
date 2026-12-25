"""Measure the error of the digital state on many random synthetic racks, day by day."""
import argparse
import logging
from collections.abc import Callable
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from data.faults import (
    add_error_codes,
    add_supply_wobble,
    freeze,
    glitch,
    report_zero,
    shift,
    silence,
)
from data.generate import OUTPUT_DIR, add_sensor_faults, simulate_truth
from data.mismatch import (
    ALL_EFFECTS,
    HIDDEN_HEAT,
    SECOND_MASS,
    SLOW_SENSOR,
    TWICE_AS_LARGE,
    Mismatch,
    rerun_real_rack,
)
from estimation.digital_state import run_digital_state, run_versions

logger = logging.getLogger(__name__)

EVALUATION_DIR = OUTPUT_DIR / "evaluation"
ANSWERS = ["no alarm", "right cause", "cannot tell", "wrong cause"]
FIRST_SEED = 6000  # smaller seeds were used while the twin was being written
N_DAYS = 3         # day 1 calibration, day 2 healthy, day 3 with the fault
DAY_S = 24 * 3600
FAULT_END_H = 24 * N_DAYS

GENERATORS = {
    "same model": Mismatch(),
    "second thermal mass": SECOND_MASS,
    "slow thermometer": SLOW_SENSOR,
    "hidden heat": HIDDEN_HEAT,
    "all three": ALL_EFFECTS,
    "all three, twice as large": TWICE_AS_LARGE,
}
ALL_SCENARIOS = ("same model", "all three")  # the other generators run only healthy racks
HEALTHY, AFTER_FAULT = "healthy", "day 3 after the fault"
TWIN = "+ drift detection"  # the complete digital state

Fault = Callable[[pd.DataFrame, float, int], pd.DataFrame]
# Name: (what happens to the measurements, name of the cause in the log of the twin or None)
SENSOR_FAULTS: dict[str, tuple[Fault, str | None]] = {
    HEALTHY: (lambda m, start_h, seed: m, None),
    "thermometer silent 6 h": (
        lambda m, start_h, seed: silence(m, "temp_return_meas", start_h, start_h + 6), None),
    "thermometer frozen": (
        lambda m, start_h, seed: freeze(m, "temp_return_meas", start_h), "thermometer is"),
    "thermometer +1 degC": (
        lambda m, start_h, seed: shift(m, "temp_return_meas", 1.0, start_h), "thermometer is"),
    "thermometer +1 degC, 20 min": (
        lambda m, start_h, seed: glitch(m, "temp_return_meas", 1.0, start_h, start_h + 1 / 3),
        None),
    "1 % error codes": (lambda m, start_h, seed: add_error_codes(m, 0.01, seed), None),
    "power meter +1.5 kW": (
        lambda m, start_h, seed: shift(m, "it_heat_meas", 1500.0, start_h), "power meter is"),
    "power meter frozen": (lambda m, start_h, seed: freeze(m, "it_heat_meas", start_h), None),
    "power meter shows 0, 1 h": (
        lambda m, start_h, seed: report_zero(m, "it_heat_meas", start_h, start_h + 1), None),
    "fan sensor shows 0, 1 h": (
        lambda m, start_h, seed: report_zero(m, "fan_speed_meas", start_h, start_h + 1), None),
    "inlet sensor +1 degC": (
        lambda m, start_h, seed: shift(m, "temp_inlet_meas", 1.0, start_h), "inlet sensor is"),
}
CLOGGED, WOBBLING = "air flow -10 %", "supply air +-0.5 degC"  # these change the rack itself
SCENARIOS = [*SENSOR_FAULTS, CLOGGED, WOBBLING]
FLOW_LOSS, WOBBLE = 0.10, 0.5


def make_run(
    scenario: str, mismatch: Mismatch, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Return the truth, the measurements and the hour of the fault for one random rack.

    C, the air flow and the hour of the fault are random, because the twin does not know them.
    """
    rng = np.random.default_rng([seed, 3])
    heat_capacitance, air_flow = rng.uniform(150_000, 300_000), rng.uniform(1.3, 1.6)
    start_h = rng.uniform(48 + 6, 48 + 16)
    truth = simulate_truth(heat_capacitance, air_flow, N_DAYS)
    is_after = truth["time_s"] >= start_h * 3600
    if scenario == CLOGGED:
        truth["air_mass_flow"] = truth["air_mass_flow"].mask(
            is_after, (1 - FLOW_LOSS) * air_flow)
    elif scenario == WOBBLING:
        wobbling = add_supply_wobble(truth, WOBBLE)
        truth["temp_inlet"] = truth["temp_inlet"].mask(is_after, wobbling["temp_inlet"])
        truth["temp_supply"] = truth["temp_inlet"]
    truth = rerun_real_rack(truth, mismatch, heat_capacitance)
    measurements = add_sensor_faults(truth.assign(temp_return=truth["temp_sensor"]), seed)
    if scenario in SENSOR_FAULTS:
        measurements = SENSOR_FAULTS[scenario][0](measurements, start_h, seed)
    return truth, measurements, start_h


def judge(scenario: str, reasons: list[str]) -> str:
    """Compare the answers of the twin with the true cause."""
    cause = "air flow" if scenario == CLOGGED else SENSOR_FAULTS.get(scenario, (None, None))[1]
    named = [reason for reason in reasons
             if not reason.startswith(("cannot tell", "thermometer fits again"))]
    if any(cause is None or not reason.startswith(cause) for reason in named):
        return "wrong cause"
    if named:
        return "right cause"
    return "cannot tell" if reasons else "no alarm"


def evaluate_run(job: tuple[str, str, int]) -> list[dict]:
    """Return the error of every method in every block of time for one rack."""
    generator, scenario, seed = job
    truth, measurements, start_h = make_run(scenario, GENERATORS[generator], seed)
    state, versions = run_digital_state(measurements)
    time_s = truth["time_s"]
    methods = {
        "thermometer": measurements["temp_return_meas"].ffill().bfill(),
        "Kalman filter": run_versions(measurements, versions[:1]),
        "+ calibration": run_versions(measurements, versions[:2]),
        TWIN: state,
    }
    blocks = {
        "day 1": time_s < DAY_S,
        "day 2": time_s.between(DAY_S, 2 * DAY_S, inclusive="left"),
        AFTER_FAULT: time_s >= start_h * 3600,
    }
    rows = []
    for method, result in methods.items():
        has_std = isinstance(result, pd.DataFrame)
        error = (result["temp_return_est"] if has_std else result) - truth["temp_return"]
        for block, is_in in blocks.items():
            row = {"generator": generator, "scenario": scenario, "seed": seed,
                   "method": method, "block": block,
                   "rmse": float(np.sqrt((error[is_in] ** 2).mean()))}
            if has_std:
                is_covered = error.abs() <= 2 * result["temp_return_std"]
                row["covered"] = float(is_covered[is_in].mean())
            if method == TWIN:
                row["answer"] = judge(scenario, [
                    v.reason for v in versions[2:] if v.valid_from_s >= start_h * 3600])
                row["alarm_before_fault"] = any(
                    v.valid_from_s < start_h * 3600 for v in versions[2:])
            rows.append(row)
    return rows


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Return the mean over the seeds and the half width of its 95 % confidence interval."""
    keys = ["generator", "scenario", "block", "method"]
    groups = results.groupby(keys, sort=False)["rmse"]
    n_seeds = groups.count()
    half_width = stats.t.ppf(0.975, n_seeds - 1) * groups.std() / np.sqrt(n_seeds)
    covered = results.groupby(keys, sort=False)["covered"].mean()
    return pd.DataFrame({"rmse": groups.mean(), "ci95": half_width, "covered": covered,
                         "n_seeds": n_seeds}).reset_index()


def count_answers(runs: pd.DataFrame) -> pd.DataFrame:
    """Return the number of racks with every answer, 0 for an answer that never came."""
    answers = runs.groupby(["generator", "scenario"], sort=False)
    counts = answers["answer"].value_counts().unstack(fill_value=0)
    counts = counts.reindex(columns=ANSWERS, fill_value=0)
    counts["alarm before the fault"] = answers["alarm_before_fault"].sum()
    return counts


def log_tables(summary: pd.DataFrame, counts: pd.DataFrame) -> None:
    """Log the mean errors in degC and what the twin has said about every scenario."""
    healthy = summary[summary["scenario"] == HEALTHY]
    after = summary[summary["block"] == AFTER_FAULT]
    for title, table, index in (
        ("Healthy racks, RMSE in degC", healthy, ["generator", "block"]),
        ("After the fault, RMSE in degC", after, ["generator", "scenario"]),
    ):
        means = table.pivot_table("rmse", index, "method", sort=False)
        logger.info("\n%s\n%s", title, means.round(2).to_string())
    logger.info("\nAnswers of the twin, number of racks\n%s", counts.to_string())


def evaluate(n_seeds: int, output_dir: Path) -> None:
    """Run all scenarios on both kinds of racks and save the tables."""
    seeds = range(FIRST_SEED, FIRST_SEED + n_seeds)
    jobs = [(generator, scenario, seed) for generator in GENERATORS for seed in seeds
            for scenario in (SCENARIOS if generator in ALL_SCENARIOS else [HEALTHY])]
    logger.info("%d runs", len(jobs))
    with Pool() as pool:
        rows = [row for part in pool.imap(evaluate_run, jobs, chunksize=4) for row in part]
    results = pd.DataFrame(rows)
    summary = summarize(results)
    is_twin = (results["method"] == TWIN) & (results["block"] == "day 2")
    counts = count_answers(results[is_twin])

    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "runs.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    counts.reset_index().to_csv(output_dir / "answers.csv", index=False)
    log_tables(summary, counts)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=30, help="number of random racks")
    args = parser.parse_args()
    if args.seeds < 2:
        parser.error("a confidence interval needs at least 2 seeds")
    evaluate(args.seeds, EVALUATION_DIR)
