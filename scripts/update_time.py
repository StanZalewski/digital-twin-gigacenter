"""Measure how long one update of the digital state takes (docs/live_updates.md)."""
import argparse
import logging
import time

import numpy as np
import pandas as pd

from data.faults import shift
from data.generate import RACK_ID, add_sensor_faults, simulate_truth
from data.racks import coupling_matrix, simulate_racks
from estimation.digital_state import run_digital_state
from estimation.live import LiveTwin

logger = logging.getLogger(__name__)

UPDATE_ROWS = 60  # steps, an update every 10 min
FAULT_H = 30      # h, start of the fault that nobody can explain


def make_racks(n_racks: int, n_days: int) -> pd.DataFrame:
    """Return the measurements of one rack for n_days, or of several racks in a row for 2 days."""
    if n_racks == 1:
        return add_sensor_faults(simulate_truth(n_days=n_days))
    return add_sensor_faults(simulate_racks(coupling_matrix(n_racks)))


def time_updates(measurements: pd.DataFrame) -> tuple[float, float]:
    """Return the time in s to calculate everything again and to add only the last 10 min."""
    start = time.perf_counter()
    run_digital_state(measurements)
    all_again_s = time.perf_counter() - start

    twin = LiveTwin()
    times_s = measurements["time_s"]
    is_last = times_s >= times_s.unique()[-UPDATE_ROWS]
    before = measurements[~is_last]
    for _, rows in before.groupby(before["time_s"] // 21_600):  # 6 h
        twin.update(rows.reset_index(drop=True))
    start = time.perf_counter()
    twin.update(measurements[is_last].reset_index(drop=True))
    return all_again_s, time.perf_counter() - start


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, nargs="+", default=[2, 7, 30])
    parser.add_argument("--racks", type=int, nargs="+", default=[1, 10, 100])
    args = parser.parse_args()
    if min(args.days) < 2 or min(args.racks) < 1:
        parser.error("need at least 2 days, because day 1 is the calibration, and 1 rack")

    logger.info("One processor core, time in s: everything again / only the last 10 min")
    for n_days in args.days:
        healthy = make_racks(1, n_days)
        # Without the server thermometer nobody can tell the cause, so the twin asks again
        unclear = shift(healthy, "temp_return_meas", 1.0, FAULT_H, RACK_ID).assign(
            temp_server_meas=np.nan)
        for name, table in (("healthy", healthy), ("unclear alarm", unclear)):
            logger.info("%3d days, 1 rack, %-13s %7.2f / %.3f", n_days, name, *time_updates(table))
    for n_racks in args.racks:
        table = make_racks(n_racks, 2)
        logger.info("  2 days, %d racks %20.2f / %.3f", n_racks, *time_updates(table))
