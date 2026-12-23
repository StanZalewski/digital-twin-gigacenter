"""Scenario: a clogged filter reduces the air flow of the rack during the run."""
import pandas as pd

from model.simulation import run_simulation_list_mode
from scripts.one_rack_check import AIR_MASS_FLOW, HEAT_CAPACITANCE, STEP, TEMP_SUPPLY

DRIFT_START_S = 36 * 3600  # s, day 2, 12:00
FLOW_LOSS = 0.10           # -, assumption: the rack loses 10 % of its air flow
DRIFTED_FLOW = (1 - FLOW_LOSS) * AIR_MASS_FLOW  # kg/s


def add_flow_drift(truth: pd.DataFrame) -> pd.DataFrame:
    """Recompute the run with a lower air flow after the drift start.

    The fan speed does not change: the fans work as before, but less air gets through.
    """
    drifted = truth.copy()
    is_after = truth["time_s"] >= DRIFT_START_S
    after = truth[is_after]
    temp_return, cooling_power = run_simulation_list_mode(
        after["temp_return"].iloc[0], after["temp_outside"].tolist(), TEMP_SUPPLY,
        after["it_heat"].tolist(), DRIFTED_FLOW, HEAT_CAPACITANCE, STEP,
    )
    drifted.loc[is_after, "temp_return"] = temp_return[:-1]
    drifted.loc[is_after, "cooling_power"] = cooling_power
    drifted.loc[is_after, "air_mass_flow"] = DRIFTED_FLOW
    return drifted
