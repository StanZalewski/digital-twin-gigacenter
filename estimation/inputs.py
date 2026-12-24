"""Inputs of the rack model without gaps, and how wrong every value can be."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from data.generate import FAN_NOISE_REL, FAN_SPEED, HEAT_NOISE_REL, SUPPLY_NOISE_STD
from scripts.one_rack_check import STEP

MAX_READING_AGE = 9      # steps, 3 periods of a 30 s sensor, after that the sensor is silent
MEMORY_STEPS = 13        # steps, the rack forgets an error after its time constant, 133 s
OLD_READING_ERROR = 0.5  # -, assumption: during a silence load and fan speed can change by half
OLD_SUPPLY_ERROR = 1.0   # degC, assumption: during a silence supply air can change by 1 degC


@dataclass(frozen=True)
class ModelInputs:
    """Inputs of model A for every row and the variance of their errors."""

    it_heat: np.ndarray        # W
    air_mass_flow: np.ndarray  # kg/s
    temp_supply: np.ndarray    # degC
    heat_var: np.ndarray       # W^2
    flow_var: np.ndarray       # (kg/s)^2
    supply_var: np.ndarray     # degC^2
    age: np.ndarray            # steps, age of the oldest of the three readings


def drop_frozen(values: pd.Series) -> pd.Series:
    """Keep only readings that differ from the previous one, a frozen meter repeats itself."""
    readings = values.dropna()
    return readings[readings.diff() != 0].reindex(values.index)


def hold_last_reading(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Fill the gaps with the last reading and count how many steps old it is."""
    n_readings = values.notna().cumsum()
    if n_readings.iloc[-1] == 0:
        raise ValueError(f"{values.name} has no readings")
    age = values.groupby(n_readings).cumcount()
    age = age.where(n_readings > 0, len(values))  # before the first reading nothing is known
    return values.ffill().bfill().to_numpy(), age.to_numpy()


def error_variance(age: np.ndarray, noise: float, old_error: float) -> np.ndarray:
    """Variance that the error of a reading adds in one step.

    A held reading repeats the same error, so n steps give n^2 variances and not n.
    That is 1 + 3 + 5 + ..., so 2 * age + 1 in every step, until the rack forgets.
    """
    error = np.where(age <= MAX_READING_AGE, noise, old_error)
    return error**2 * (2 * np.minimum(age, MEMORY_STEPS) + 1)


def prepare_inputs(measurements: pd.DataFrame, air_mass_flow: float) -> ModelInputs:
    """Return the model inputs, air_mass_flow is the flow at the nominal fan speed.

    The flow follows the measured fan speed, so the model also works with a controller.

    Raises:
        ValueError: If rows are missing or belong to several racks, every row is one step.
    """
    if (measurements["time_s"].diff().iloc[1:] != STEP).any():
        raise ValueError(f"Need the rows of one rack, one every {STEP} s")
    it_heat, heat_age = hold_last_reading(drop_frozen(measurements["it_heat_meas"]))
    fan_speed, fan_age = hold_last_reading(measurements["fan_speed_meas"])
    temp_supply, supply_age = hold_last_reading(measurements["temp_supply_meas"])
    flow = air_mass_flow * fan_speed / FAN_SPEED
    return ModelInputs(
        it_heat=it_heat,
        air_mass_flow=flow,
        temp_supply=temp_supply,
        heat_var=it_heat**2 * error_variance(heat_age, HEAT_NOISE_REL, OLD_READING_ERROR),
        flow_var=flow**2 * error_variance(fan_age, FAN_NOISE_REL, OLD_READING_ERROR),
        supply_var=error_variance(supply_age, SUPPLY_NOISE_STD, OLD_SUPPLY_ERROR),
        age=np.maximum.reduce([heat_age, fan_age, supply_age]),
    )
