"""Scenario: a clogged filter reduces the air flow of the rack during the run."""
import pandas as pd

from data.generate import rerun_model
from scripts.one_rack_check import AIR_MASS_FLOW

DRIFT_START_S = 36 * 3600  # s, day 2, 12:00
FLOW_LOSS = 0.10           # -, assumption: the rack loses 10 % of its air flow
DRIFTED_FLOW = (1 - FLOW_LOSS) * AIR_MASS_FLOW  # kg/s

DAY_S = 24 * 3600  # s


def add_flow_drift(truth: pd.DataFrame) -> pd.DataFrame:
    """Recompute the run with a lower air flow after the drift start.

    The fan speed does not change: the fans work as before, but less air gets through.
    """
    is_before = truth["time_s"] < DRIFT_START_S
    air_mass_flow = truth["air_mass_flow"].where(is_before, DRIFTED_FLOW)
    return rerun_model(truth.assign(air_mass_flow=air_mass_flow))


def add_slow_clogging(truth: pd.DataFrame, loss_per_day: float) -> pd.DataFrame:
    """Recompute the run for a filter that gets a bit more clogged in every step from day 2 on."""
    days = (truth["time_s"] / DAY_S - 1).clip(lower=0)
    return rerun_model(truth.assign(air_mass_flow=AIR_MASS_FLOW * (1 - loss_per_day * days)))
