"""The thermometer inside a server works as a second, independent power meter."""
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from data.generate import FAN_SPEED, MIN_AIR_FLOW
from estimation.inputs import MAX_READING_AGE
from estimation.model_version import ModelVersion
from scripts.one_rack_check import AIR_MASS_FLOW

BLOCK_S = 600       # s, the calibration uses medians over 10 min
BLOCK_ERROR = 0.15  # degC, their typical error
WATT_PER_KW = 1000

# With less air the same heat warms a server more: warming ~ air flow ** -exponent. On real servers
# the exponent is 0.5 for a processor and 0.9 for the expansion cards, see docs/data_contract.md
TYPICAL_EXPONENT = 0.7  # -
EXPONENT_STD = 0.05     # -, small, so the noise of the fan sensor does not change the exponent
OFFSET_STD = 0.3        # degC, assumption: typical error of a thermometer in a server


def relative_air_flow(rack: pd.DataFrame, model: ModelVersion) -> pd.Series:
    """Air flow divided by the nominal one."""
    fan_speed = rack["fan_speed_meas"].ffill(limit=MAX_READING_AGE) / FAN_SPEED
    return (model.air_mass_flow / AIR_MASS_FLOW * fan_speed).clip(lower=MIN_AIR_FLOW)


def degrees_per_watt(rack: pd.DataFrame, model: ModelVersion) -> pd.Series:
    """Warming of a server by 1 W at the present air flow."""
    return model.server_resistance * relative_air_flow(rack, model) ** -model.server_exponent


def cold_server(rack: pd.DataFrame, model: ModelVersion) -> pd.Series:
    """Temperature that the server thermometer would show without any heat."""
    inlet = rack["temp_inlet_meas"].ffill(limit=MAX_READING_AGE) + model.inlet_offset
    return inlet + model.server_offset


def heat_from_server(rack: pd.DataFrame, model: ModelVersion) -> pd.Series:
    """Heat of the rack in W, calculated without the power meter."""
    warming = rack["temp_server_meas"] - cold_server(rack, model)
    return (warming / degrees_per_watt(rack, model)).clip(lower=0)


def calibrate_server(day_1: pd.DataFrame, model: ModelVersion) -> ModelVersion:
    """Compare the server thermometer with the power meter and save the result in the model."""
    without_offset = replace(model, server_offset=0.0)
    table = pd.DataFrame({
        "difference": day_1["temp_server_meas"] - cold_server(day_1, without_offset),
        "heat_kw": day_1["it_heat_meas"] / WATT_PER_KW,
        "air_flow": relative_air_flow(day_1, model),
    })
    medians = table.groupby(day_1["time_s"] // BLOCK_S).median().dropna()
    if medians.empty:
        return model  # this rack has no such thermometer

    def residuals(guess: np.ndarray) -> np.ndarray:
        offset, per_kw, exponent = guess
        warming = per_kw * medians["heat_kw"] * medians["air_flow"] ** -exponent
        misfit = (offset + warming - medians["difference"]) / BLOCK_ERROR
        # The offset shows only when the load changes and the exponent when the fans change their
        # speed. Otherwise these two rows keep them at their typical values
        typical = [offset / OFFSET_STD, (exponent - TYPICAL_EXPONENT) / EXPONENT_STD]
        return np.append(misfit, typical)

    fit = least_squares(residuals, x0=[0.0, 1.0, TYPICAL_EXPONENT])
    offset, per_kw, exponent = fit.x.tolist()
    return replace(model, server_offset=offset, server_resistance=per_kw / WATT_PER_KW,
                   server_exponent=exponent)


def rescale_server(window: pd.DataFrame, model: ModelVersion) -> ModelVersion:
    """Find the warming of a server again after the air flow has changed.

    The exponent is not exact, so without this the error would grow with every change.
    """
    seen = heat_from_server(window, model).dropna().median()
    scale = seen / window["power_meter"].dropna().median()
    if np.isnan(scale):
        return model  # one of the two sensors is silent
    return replace(model, server_resistance=scale * model.server_resistance)
