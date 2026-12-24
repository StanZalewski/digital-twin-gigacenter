"""Break the data on purpose, to check what the digital twin does then."""
import numpy as np
import pandas as pd

from data.generate import SEED
from model.simulation import model_a_step
from scripts.one_rack_check import AIR_MASS_FLOW, HEAT_CAPACITANCE, STEP, TEMP_SUPPLY

ERROR_CODES = (0.0, 85.0)  # degC, typical values sent by a broken digital thermometer
WOBBLE_PERIOD_S = 3600     # s, assumption: the cooling unit switches about once per hour


def silence(measurements: pd.DataFrame, sensor: str, start_h: float, end_h: float) -> pd.DataFrame:
    """The sensor sends nothing between start_h and end_h."""
    is_silent = measurements["time_s"].between(start_h * 3600, end_h * 3600)
    return measurements.assign(**{sensor: measurements[sensor].mask(is_silent)})


def freeze(measurements: pd.DataFrame, sensor: str, start_h: float) -> pd.DataFrame:
    """The sensor repeats its last reading from start_h on."""
    values = measurements[sensor]
    is_frozen = measurements["time_s"] >= start_h * 3600
    return measurements.assign(**{sensor: values.mask(is_frozen, values.mask(is_frozen).ffill())})


def shift(measurements: pd.DataFrame, sensor: str, offset: float, start_h: float) -> pd.DataFrame:
    """The sensor reads too much (or too little) by a constant offset from start_h on."""
    is_shifted = measurements["time_s"] >= start_h * 3600
    return measurements.assign(**{sensor: measurements[sensor] + offset * is_shifted})


def add_error_codes(measurements: pd.DataFrame, share: float) -> pd.DataFrame:
    """The thermometer sends an error code instead of the temperature from time to time."""
    rng = np.random.default_rng([SEED, 2])
    codes = rng.choice(ERROR_CODES, len(measurements))
    is_wrong = rng.random(len(measurements)) < share
    return measurements.assign(
        temp_return_meas=measurements["temp_return_meas"].mask(is_wrong, codes)
    )


def add_supply_wobble(truth: pd.DataFrame, amplitude: float) -> pd.DataFrame:
    """Recompute the truth for supply air that goes up and down by amplitude in degC."""
    wave = np.sin(2 * np.pi * truth["time_s"].to_numpy() / WOBBLE_PERIOD_S)
    temp_supply = TEMP_SUPPLY + amplitude * wave
    temps, powers = [truth["temp_return"].iloc[0]], []
    for outside, supply, heat in zip(truth["temp_outside"], temp_supply, truth["it_heat"]):
        temp, power = model_a_step(
            temps[-1], outside, supply, heat, AIR_MASS_FLOW, HEAT_CAPACITANCE, STEP
        )
        temps.append(temp)
        powers.append(power)
    return truth.assign(temp_supply=temp_supply, temp_return=temps[:-1], cooling_power=powers)
