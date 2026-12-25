"""Find out how bad the sensors can be before the twin is no better than the thermometer alone."""
import argparse
import logging
from multiprocessing import Pool

import numpy as np
import pandas as pd

from data.generate import OUTPUT_DIR, server_temperature
from data.mismatch import ALL_EFFECTS, Mismatch
from estimation.digital_state import run_digital_state
from scripts.evaluate import CLOGGED, DAY_S, HEALTHY, make_run
from scripts.one_rack_check import STEP

logger = logging.getLogger(__name__)

SENSITIVITY_DIR = OUTPUT_DIR / "sensitivity"
FIRST_SEED = 7000
FIRST_CLOGGED_SEED = 7100
SLOW_PERIODS_S = [10, 30, 60, 90]   # s, slower sensors give no calibration and no alarm
AVERAGE_ROWS = 30  # steps, 5 min, the simplest way to get rid of the noise
GENERATORS = {"same model": Mismatch(), "all three": ALL_EFFECTS}
NOISE = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]             # -, times the noise of the data contract
PERIODS_S = [10, 30, 60, 90, 120, 300, 600]         # s, time between two readings
MISSING = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95]         # -, share of lost readings
SENSORS = {
    "temp_return_meas": "temp_sensor", "it_heat_meas": "it_heat", "temp_inlet_meas": "temp_inlet",
    "temp_supply_meas": "temp_supply", "fan_speed_meas": "fan_speed",
    "air_mass_flow_meas": "air_mass_flow", "temp_server_meas": "temp_server",
}  # reading: true value


def scale_noise(
    measurements: pd.DataFrame, truth: pd.DataFrame, factor: float, sensors: list[str]
) -> pd.DataFrame:
    """Make the noise of some sensors larger or smaller, the gaps stay where they are."""
    noisy = {
        sensor: truth[SENSORS[sensor]] + factor * (measurements[sensor] - truth[SENSORS[sensor]])
        for sensor in sensors
    }
    return measurements.assign(**noisy)


def keep_rows(measurements: pd.DataFrame, is_kept: np.ndarray) -> pd.DataFrame:
    """Remove the readings of all sensors in the other rows, as if the network were down."""
    sensors = list(SENSORS)
    return measurements.assign(**{name: measurements[name].where(is_kept) for name in sensors})


def change(
    study: str, level: float, measurements: pd.DataFrame, truth: pd.DataFrame, seed: int
) -> pd.DataFrame:
    """Return the measurements with sensors of another quality."""
    if study == "noise of the thermometer":
        return scale_noise(measurements, truth, level, ["temp_return_meas"])
    if study == "noise of all sensors":
        return scale_noise(measurements, truth, level, list(SENSORS))
    if study == "time between readings":
        return keep_rows(measurements, np.arange(len(measurements)) % (level // STEP) == 0)
    rng = np.random.default_rng([seed, 5])
    return keep_rows(measurements, rng.random(len(measurements)) >= level)


STUDIES = {
    "noise of the thermometer": NOISE, "noise of all sensors": NOISE,
    "time between readings": PERIODS_S, "lost readings": MISSING,
}


def run_level(job: tuple[str, float, str, int]) -> dict:
    """Return the errors on the healthy day 2 for one rack and one quality of the sensors."""
    study, level, generator, seed = job
    truth, measurements, _ = make_run(HEALTHY, GENERATORS[generator], seed)
    is_used = truth["time_s"] < 2 * DAY_S
    truth, measurements = truth[is_used], measurements[is_used]
    truth = truth.assign(temp_server=server_temperature(truth))
    measurements = change(study, level, measurements, truth, seed)
    state, versions = run_digital_state(measurements)
    readings = measurements["temp_return_meas"]
    methods = {
        "thermometer": readings.ffill(),
        "mean of 5 min": readings.rolling(AVERAGE_ROWS, min_periods=1).mean().ffill(),
        "twin": state["temp_return_est"],
    }
    is_day_2 = truth["time_s"] >= DAY_S
    row = {"study": study, "level": level, "generator": generator, "seed": seed,
           "false_alarm": len(versions) > 2}
    for name, values in methods.items():
        error = (values - truth["temp_return"])[is_day_2]
        row[name] = float(np.sqrt((error**2).mean()))
    is_covered = (state["temp_return_est"] - truth["temp_return"]).abs() <= (
        2 * state["temp_return_std"])
    row["covered"] = float(is_covered[is_day_2].mean())
    return row


def run_clogged(job: tuple[int, int]) -> dict:
    """Return when the twin names a clogged filter, in a rack with slow sensors."""
    period_s, seed = job
    _, measurements, fault_h = make_run(CLOGGED, ALL_EFFECTS, seed)
    slow = change("time between readings", period_s, measurements, measurements, seed)
    versions = [v for v in run_digital_state(slow)[1][2:] if v.valid_from_s >= fault_h * 3600]
    hours = [v.valid_from_s / 3600 - fault_h for v in versions if v.reason.startswith("air flow")]
    is_wrong = [v.knows_cause and not v.reason.startswith(("air flow", "thermometer fits again"))
                for v in versions]
    return {"period_s": period_s, "named": bool(hours), "delay_h": min(hours, default=np.nan),
            "wrong_cause": any(is_wrong)}


def summarize_clogged(runs: pd.DataFrame) -> pd.DataFrame:
    """Return how many clogged filters were named, after how long, and the wrong causes."""
    return runs.groupby("period_s").agg(
        racks=("named", "size"), named=("named", "sum"), median_delay_h=("delay_h", "median"),
        wrong_cause=("wrong_cause", "sum"),
    ).round(4).reset_index()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("estimation").setLevel(logging.ERROR)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=30, help="number of random racks")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("need at least 1 rack")

    jobs = [(study, level, generator, seed)
            for study, levels in STUDIES.items() for level in levels for generator in GENERATORS
            for seed in range(FIRST_SEED, FIRST_SEED + args.seeds)]
    logger.info("%d runs", len(jobs))
    with Pool() as pool:
        results = pd.DataFrame(pool.imap(run_level, jobs, chunksize=4))
        clogged = summarize_clogged(pd.DataFrame(pool.map(run_clogged, [
            (period_s, FIRST_CLOGGED_SEED + k)
            for period_s in SLOW_PERIODS_S for k in range(args.seeds)])))
    keys = ["study", "generator", "level"]
    summary = results.groupby(keys, sort=False).agg(
        **{name: (name, "mean") for name in ("thermometer", "mean of 5 min", "twin", "covered")},
        false_alarms=("false_alarm", "sum"),
    )
    SENSITIVITY_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(SENSITIVITY_DIR / "runs.csv", index=False)
    summary.reset_index().to_csv(SENSITIVITY_DIR / "summary.csv", index=False)
    logger.info("RMSE on day 2 in degC, mean of %d racks\n%s", args.seeds,
                summary.round(3).to_string())
    clogged.to_csv(SENSITIVITY_DIR / "slow_sensors.csv", index=False)
    logger.info("Air flow -10 %% with slow sensors\n%s", clogged.to_string(index=False))
