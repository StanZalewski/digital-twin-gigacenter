"""Show what the digital twin does when sensors or the cooling break."""
import logging

import numpy as np
import pandas as pd

from data.controlled import add_pi_control
from data.drift import add_flow_drift
from data.faults import add_error_codes, add_supply_wobble, freeze, shift, silence
from data.generate import add_sensor_faults, simulate_truth
from estimation.calibrate import SECONDS_PER_DAY
from estimation.digital_state import run_digital_state

logger = logging.getLogger(__name__)


def make_scenarios() -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Return the truth and the measurements of every scenario, faults start on day 2."""
    truth = simulate_truth()
    healthy = add_sensor_faults(truth)
    clogged = add_flow_drift(truth)
    controlled = add_pi_control(truth)
    wobbling = add_supply_wobble(truth, amplitude=0.5)
    return {
        "healthy": (truth, healthy),
        "PI controller": (controlled, add_sensor_faults(controlled)),
        "supply air +-0.5 degC": (wobbling, add_sensor_faults(wobbling)),
        "air flow -10 %": (clogged, add_sensor_faults(clogged)),
        "thermometer +1 degC": (truth, shift(healthy, "temp_return_meas", 1.0, start_h=36)),
        "thermometer frozen": (truth, freeze(healthy, "temp_return_meas", start_h=36)),
        "1 % error codes": (truth, add_error_codes(healthy, share=0.01)),
        "power meter silent 1 h": (truth, silence(healthy, "it_heat_meas", 31.8, 32.8)),
        "power meter frozen": (truth, freeze(healthy, "it_heat_meas", start_h=31.8)),
        # Known limits, see docs/data_contract.md
        "power meter +1.5 kW": (truth, shift(healthy, "it_heat_meas", 1500.0, start_h=36)),
        "supply sensor +1 degC": (truth, shift(healthy, "temp_supply_meas", 1.0, start_h=36)),
    }


def faults_check() -> None:
    """Log the error on day 2 and the decision of the digital state for every scenario."""
    logger.info("%-23s %-7s %-6s %s", "RMSE on day 2 [degC]", "sensor", "twin", "last decision")
    for name, (truth, measurements) in make_scenarios().items():
        is_day_2 = truth["time_s"] >= SECONDS_PER_DAY
        state, versions = run_digital_state(measurements)
        sensor_error = (measurements["temp_return_meas"] - truth["temp_return"])[is_day_2]
        twin_error = (state["temp_return_est"] - truth["temp_return"])[is_day_2]
        logger.info(
            "%-23s %-7.2f %-6.2f %s", name, np.sqrt((sensor_error**2).mean()),
            np.sqrt((twin_error**2).mean()), versions[-1].reason,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    faults_check()
