"""A rack that does not obey model A, to check the twin on something it does not know.

All other synthetic data come from model A, the same model that the twin uses, so their results
are too good. Here the "real" rack has three effects that model A does not have.
"""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from model.steady_state import C_A
from scripts.one_rack_check import HEAT_CAPACITANCE, STEP

SUBSTEPS = 5  # -, steps of 2 s, so the fast air node stays stable


@dataclass(frozen=True)
class Mismatch:
    """What the real rack has and model A does not have, 0 switches an effect off."""

    metal_share: float = 0.0    # -, share of C in the metal, which only the air can warm or cool
    metal_exchange: float = 1.0  # W/K, heat exchange between the metal and the air
    sensor_lag_s: float = 0.0   # s, time constant of the thermometer
    extra_heat: float = 0.0     # W, heat that no power meter sees, largest value during the day


# Assumptions, chosen to be large enough to matter and still possible in a real room
SECOND_MASS = Mismatch(metal_share=0.6, metal_exchange=400.0)
SLOW_SENSOR = Mismatch(sensor_lag_s=60.0)
HIDDEN_HEAT = Mismatch(extra_heat=600.0)
ALL_EFFECTS = replace(SECOND_MASS, sensor_lag_s=60.0, extra_heat=600.0)
TWICE_AS_LARGE = Mismatch(
    metal_share=0.6, metal_exchange=200.0, sensor_lag_s=120.0, extra_heat=1200.0
)


def hidden_heat(time_s: np.ndarray, largest: float) -> np.ndarray:
    """Heat of lights, people and warm walls: 0 at 3 h at night, largest at 15 h."""
    return largest * (0.5 + 0.5 * np.sin(2 * np.pi * (time_s - 9 * 3600) / 86400))


def rerun_real_rack(
    truth: pd.DataFrame, mismatch: Mismatch, heat_capacitance: float = HEAT_CAPACITANCE
) -> pd.DataFrame:
    """Compute the temperature of one rack again with the effects that model A does not have.

    temp_return is the true air temperature. The column temp_sensor is what a thermometer
    without noise would show. cooling_power stays as it was in model A.
    """
    dt = STEP / SUBSTEPS
    c_metal = mismatch.metal_share * heat_capacitance
    c_air = heat_capacitance - c_metal
    heat = truth["it_heat"] + hidden_heat(truth["time_s"].to_numpy(), mismatch.extra_heat)
    air = metal = sensor = float(truth["temp_return"].iloc[0])
    temps = np.zeros((len(truth), 2))
    rows = zip(heat, truth["air_mass_flow"], truth["temp_inlet"])
    for k, (heat_k, flow, inlet) in enumerate(rows):
        temps[k] = air, sensor
        for _ in range(SUBSTEPS):
            to_metal = mismatch.metal_exchange * (air - metal) if c_metal > 0 else 0.0
            air_rate = (heat_k - flow * C_A * (air - inlet) - to_metal) / c_air
            metal += dt * to_metal / c_metal if c_metal > 0 else 0.0
            sensor += dt * (air - sensor) / max(mismatch.sensor_lag_s, dt)
            air += dt * air_rate
    if mismatch.sensor_lag_s == 0:
        temps[:, 1] = temps[:, 0]
    return truth.assign(temp_return=temps[:, 0], temp_sensor=temps[:, 1])
