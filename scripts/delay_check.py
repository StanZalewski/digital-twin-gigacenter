"""Measure how well the delay of the thermometer is found from the data (docs/time_sync.md)."""
import argparse
import logging
from multiprocessing import Pool

import numpy as np
import pandas as pd

from data.generate import OUTPUT_DIR, add_sensor_faults, simulate_truth
from data.mismatch import ALL_EFFECTS, Mismatch, rerun_real_rack
from data.sync import synchronize
from data.telemetry import SENSOR_TIMING, make_raw_telemetry
from estimation.calibrate import calibrate
from estimation.delays import find_thermometer_delay
from scripts.compare_detectors import moved_load

logger = logging.getLogger(__name__)

FIRST_SEED = 5000
THERMOMETER, POWER_METER = "temp_return_meas", "it_heat_meas"
OTHER_DELAY_S = 60.0  # s, unknown extra delay of all the other sensors in the last test
RACKS = {"same model": Mismatch(), "all three": ALL_EFFECTS}


def make_telemetry(rack: str, n_days: int, seed: int) -> tuple[pd.DataFrame, float, float]:
    """Return the telemetry of a random rack, the true delay of its thermometer and its C."""
    rng = np.random.default_rng([seed, 4])
    heat_capacitance, air_flow = rng.uniform(150_000, 300_000), rng.uniform(1.3, 1.6)
    delay_s = rng.uniform(5, 60)
    truth = simulate_truth(heat_capacitance, air_flow, n_days)
    truth["it_heat"] = moved_load(truth["time_s"].to_numpy(), seed)
    truth = rerun_real_rack(truth, RACKS[rack], heat_capacitance)
    measurements = add_sensor_faults(truth.assign(temp_return=truth["temp_sensor"]), seed)
    telemetry = make_raw_telemetry(measurements)
    is_thermometer = telemetry["sensor"] == THERMOMETER
    telemetry["arrival_s"] += (delay_s - SENSOR_TIMING[THERMOMETER].delay_s) * is_thermometer
    return telemetry.sort_values("arrival_s", ignore_index=True), delay_s, heat_capacitance


def run_job(job: tuple[str, int, int]) -> dict:
    """Find the delay of one rack and calibrate C with the true, the found and no delay."""
    rack, n_days, seed = job
    telemetry, delay_s, heat_capacitance = make_telemetry(rack, n_days, seed)
    found = find_thermometer_delay(telemetry)
    found_s = found.delay_s + SENSOR_TIMING[POWER_METER].delay_s
    is_other = ~telemetry["sensor"].isin([THERMOMETER, POWER_METER])
    others_late = telemetry.assign(arrival_s=telemetry["arrival_s"] + OTHER_DELAY_S * is_other)
    row = {"rack": rack, "days": n_days, "seed": seed, "true_delay_s": delay_s,
           "error_s": found_s - delay_s, "expected_error_s": found.delay_error_s}
    for name, table, used_s in (
        ("true delay", telemetry, delay_s),
        ("found delay", telemetry, found_s),
        ("delay of the contract", telemetry, SENSOR_TIMING[THERMOMETER].delay_s),
        ("true delay, others 60 s late", others_late, delay_s),
    ):
        c_value = calibrate(synchronize(table, found_delays={THERMOMETER: used_s})).heat_capacitance
        row[f"C error, {name}"] = c_value / heat_capacitance - 1
    return row


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=100, help="number of random racks")
    args = parser.parse_args()
    if args.seeds < 2:
        parser.error("need at least 2 racks")
    jobs = [(rack, n_days, seed) for rack in RACKS for n_days in (1, 3, 7)
            for seed in range(FIRST_SEED, FIRST_SEED + args.seeds)]
    with Pool() as pool:
        results = pd.DataFrame(pool.imap(run_job, jobs, chunksize=4))
    output_dir = OUTPUT_DIR / "delays"
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "delays.csv", index=False)
    groups = results.groupby(["rack", "days"], sort=False)
    table = pd.DataFrame({
        "mean error s": groups["error_s"].mean(),
        "std of the error s": groups["error_s"].std(),
        "std expected s": groups["expected_error_s"].median(),
        "largest error s": groups["error_s"].apply(lambda error: error.abs().max()),
    })
    for column in results.columns[results.columns.str.startswith("C error")]:
        table[column] = groups[column].apply(lambda error: 100 * np.sqrt((error**2).mean()))
    logger.info("C error is the RMS over the racks in %%\n%s", table.round(1).T.to_string())
