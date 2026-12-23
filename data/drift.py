"""Scenario: a clogged filter reduces the air flow of the rack during the run."""
import pandas as pd

from model.room_dynamics import euler_loop
from scripts.one_rack_check import AIR_MASS_FLOW, HEAT_CAPACITANCE, STEP, TEMP_SUPPLY

DRIFT_START_S = 36 * 3600  # s, day 2, 12:00
FLOW_LOSS = 0.10           # -, assumption: the rack loses 10 % of its air flow
DRIFTED_FLOW = (1 - FLOW_LOSS) * AIR_MASS_FLOW  # kg/s


def add_flow_drift(truth: pd.DataFrame) -> pd.DataFrame:
    """Recompute the true temperature with a lower air flow after the drift start."""
    drifted = truth.copy()
    is_after = truth["time_s"] >= DRIFT_START_S
    temp_return = euler_loop(
        truth.loc[is_after, "temp_return"].iloc[0], TEMP_SUPPLY, STEP,
        truth.loc[is_after, "it_heat"].tolist(), DRIFTED_FLOW, HEAT_CAPACITANCE,
    )
    drifted.loc[is_after, "temp_return"] = temp_return[:-1]
    return drifted
