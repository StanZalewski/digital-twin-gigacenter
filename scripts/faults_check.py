"""Show what the digital twin does when sensors or the cooling break."""
import logging

import numpy as np
import pandas as pd

from data.controlled import add_pi_control
from data.drift import add_flow_drift, add_slow_clogging
from data.faults import add_error_codes, add_supply_wobble, freeze, shift, silence
from data.generate import add_sensor_faults, simulate_truth
from estimation.calibrate import SECONDS_PER_DAY
from estimation.digital_state import run_digital_state

logger = logging.getLogger(__name__)

CLOGGING_PER_DAY = 0.02  # -, assumption: a dusty filter loses 2 % of its air flow every day
CLOGGING_DAYS = 8


def make_scenarios() -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Return the truth and the measurements of every scenario, faults start on day 2."""
    truth = simulate_truth()
    healthy = add_sensor_faults(truth)
    clogged = add_flow_drift(truth)
    slowly_clogged = add_slow_clogging(simulate_truth(n_days=CLOGGING_DAYS), CLOGGING_PER_DAY)
    controlled = add_pi_control(truth)
    wobbling = add_supply_wobble(truth, amplitude=0.5)
    wrong_power = shift(healthy, "it_heat_meas", 1500.0, start_h=36)
    return {
        "healthy": (truth, healthy),
        "PI controller": (controlled, add_sensor_faults(controlled)),
        "supply air +-0.5 degC": (wobbling, add_sensor_faults(wobbling)),
        "air flow -10 %": (clogged, add_sensor_faults(clogged)),
        "air flow -2 % a day": (slowly_clogged, add_sensor_faults(slowly_clogged)),
        "thermometer +1 degC": (truth, shift(healthy, "temp_return_meas", 1.0, start_h=36)),
        "thermometer frozen": (truth, freeze(healthy, "temp_return_meas", start_h=36)),
        "1 % error codes": (truth, add_error_codes(healthy, share=0.01)),
        "power meter silent 1 h": (truth, silence(healthy, "it_heat_meas", 31.8, 32.8)),
        "power meter frozen": (truth, freeze(healthy, "it_heat_meas", start_h=31.8)),
        "inlet sensor +1 degC": (truth, shift(healthy, "temp_inlet_meas", 1.0, start_h=36)),
        "power meter +1.5 kW": (truth, wrong_power),
        # Two causes look the same now: the twin is wrong, but it knows that it can be wrong
        "same, no server sensor": (truth, silence(wrong_power, "temp_server_meas", 0, 48)),
    }


def root_mean_square(values: pd.Series) -> float:
    """Typical size of an error, missing values are skipped."""
    return float(np.sqrt((values**2).mean()))


def faults_check() -> None:
    """Log the error, the error the twin expects and its last decision for every scenario."""
    logger.info("From day 2 on, in degC      error of     error of  the twin  last decision")
    logger.info("                         thermometer     the twin   expects")
    for name, (truth, measurements) in make_scenarios().items():
        is_checked = truth["time_s"] >= SECONDS_PER_DAY
        state, versions = run_digital_state(measurements)
        logger.info(
            "%-24s %11.2f %12.2f %9.2f  %s", name,
            root_mean_square((measurements["temp_return_meas"] - truth["temp_return"])[is_checked]),
            root_mean_square((state["temp_return_est"] - truth["temp_return"])[is_checked]),
            root_mean_square(state["temp_return_std"][is_checked]), versions[-1].reason,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    faults_check()
