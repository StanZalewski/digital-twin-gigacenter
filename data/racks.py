"""Generate the truth for several racks that warm each other's inlet air."""
import numpy as np
import pandas as pd

from data.drift import DRIFT_START_S, DRIFTED_FLOW
from data.generate import FAN_SPEED, daily_load, outdoor_temperature
from model.simulation import model_a_step
from scripts.one_rack_check import (
    AIR_MASS_FLOW,
    HEAT_CAPACITANCE,
    N_DAYS,
    RACK_TEMP_NIGHT,
    STEP,
    TEMP_SUPPLY,
)

COUPLING = 0.05       # -, assumption: share of a neighbour's temperature rise at the inlet
LOAD_SHIFT_S = 5400   # s, assumption: every next rack starts its day load 1.5 h later


def coupling_matrix(n_racks: int, coupling: float = COUPLING) -> np.ndarray:
    """Element [i, j] is the share of the temperature rise of rack j at the inlet of rack i.

    Racks stand in a row and only neighbours warm each other. This is the only place that
    describes who warms whom, to be replaced by model A.
    """
    is_neighbour = np.eye(n_racks, k=1) + np.eye(n_racks, k=-1)
    return coupling * is_neighbour


def simulate_racks(matrix: np.ndarray, clogged_rack: int | None = None) -> pd.DataFrame:
    """Return the true values, one row per time step and rack.

    Args:
        matrix: Who warms whom, see coupling_matrix.
        clogged_rack: Number of the rack that loses air flow on day 2, None = all are clean.
    """
    n_racks = len(matrix)
    time_s = np.arange(0, N_DAYS * 24 * 3600, STEP)
    temp_outside = outdoor_temperature(time_s)
    it_heat = np.column_stack([daily_load(time_s - i * LOAD_SHIFT_S) for i in range(n_racks)])
    air_mass_flow = np.full(it_heat.shape, AIR_MASS_FLOW)
    if clogged_rack is not None:
        air_mass_flow[time_s >= DRIFT_START_S, clogged_rack - 1] = DRIFTED_FLOW

    temp_return = np.full((len(time_s) + 1, n_racks), float(RACK_TEMP_NIGHT))
    temp_inlet, cooling_power = np.zeros(it_heat.shape), np.zeros(it_heat.shape)
    for k in range(len(time_s)):
        temp_inlet[k] = TEMP_SUPPLY + matrix @ (temp_return[k] - TEMP_SUPPLY)
        for i in range(n_racks):
            temp_return[k + 1, i], cooling_power[k, i] = model_a_step(
                temp_return[k, i], temp_outside[k], temp_inlet[k, i], it_heat[k, i],
                air_mass_flow[k, i], HEAT_CAPACITANCE, STEP,
            )

    return pd.DataFrame({
        "time_s": np.repeat(time_s, n_racks),
        "rack_id": np.tile(np.arange(1, n_racks + 1), len(time_s)),
        "it_heat": it_heat.ravel(),
        "temp_return": temp_return[:-1].ravel(),  # N + 1 values, drop the last one
        "temp_outside": np.repeat(temp_outside, n_racks),
        "temp_supply": float(TEMP_SUPPLY),
        "air_mass_flow": air_mass_flow.ravel(),
        "cooling_power": cooling_power.ravel(),
        "fan_speed": FAN_SPEED,
        "temp_inlet": temp_inlet.ravel(),
    })
