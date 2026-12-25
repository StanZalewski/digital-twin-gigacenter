"""Show how much the racks warm each other and if the twin finds the rack with a problem."""
import argparse
import logging

import numpy as np
import pandas as pd

from data.faults import shift
from data.generate import add_sensor_faults
from data.racks import coupling_matrix, simulate_racks
from estimation.calibrate import SECONDS_PER_DAY
from estimation.coupling import calibrate_coupling
from estimation.digital_state import run_digital_state

logger = logging.getLogger(__name__)

BAD_RACK = 2        # number of the rack that gets the problem
FAULT_START_H = 36  # h, day 2, 12:00


def log_coupling(measurements: pd.DataFrame, true_matrix: np.ndarray) -> None:
    """Log the shares found on day 1 next to the true ones."""
    coupling = calibrate_coupling(measurements[measurements["time_s"] < SECONDS_PER_DAY])
    logger.info("Share of the temperature rise that reaches the inlet of a rack, found (true)")
    for i, rack_id in enumerate(coupling.rack_ids):
        shares = [
            f"{coupling.matrix[i, j]:5.1%} +-{coupling.matrix_error[i, j]:.1%} ({share:.0%})"
            for j, share in enumerate(true_matrix[i])
        ]
        logger.info("rack %d gets from racks 1, 2, ...:  %s", rack_id, "  ".join(shares))


def make_scenarios(matrix: np.ndarray) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Return the truth and the measurements, every problem starts on day 2 in one rack."""
    truth = simulate_racks(matrix)
    healthy = add_sensor_faults(truth)
    clogged = simulate_racks(matrix, clogged_rack=BAD_RACK)
    fault = {"start_h": FAULT_START_H, "rack_id": BAD_RACK}
    return {
        "all healthy": (truth, healthy),
        "clogged filter": (clogged, add_sensor_faults(clogged)),
        "inlet sensor +1 degC": (truth, shift(healthy, "temp_inlet_meas", 1.0, **fault)),
        "thermometer +1 degC": (truth, shift(healthy, "temp_return_meas", 1.0, **fault)),
        "power meter +1.5 kW": (truth, shift(healthy, "it_heat_meas", 1500.0, **fault)),
    }


def racks_check(n_racks: int) -> None:
    """Log the error of every rack on day 2 and every decision after the calibration."""
    matrix = coupling_matrix(n_racks)
    scenarios = make_scenarios(matrix)
    log_coupling(scenarios["all healthy"][1], matrix)
    logger.info("\nRMSE of racks 1, 2, ... on day 2 [degC], the problem is in rack %d", BAD_RACK)
    for name, (truth, measurements) in scenarios.items():
        state, versions = run_digital_state(measurements)
        is_day_2 = state["time_s"] >= SECONDS_PER_DAY
        error = (state["temp_return_est"] - truth["temp_return"])[is_day_2]
        rmse = np.sqrt((error**2).groupby(state["rack_id"]).mean())
        decisions = [f"rack {v.rack_id}: {v.reason}" for v in versions if v.version > 2]
        logger.info("%-21s %s  %s", name, " ".join(f"{value:.2f}" for value in rmse),
                    "; ".join(decisions) or "no alarm")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--racks", type=int, default=3, help="number of racks in a row")
    args = parser.parse_args()
    if args.racks < BAD_RACK:
        parser.error(f"need at least {BAD_RACK} racks")
    racks_check(args.racks)
