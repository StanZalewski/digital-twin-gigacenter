"""Inputs of the rack model without gaps, and how wrong every value can be."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from data.generate import (
    FAN_NOISE_REL,
    FAN_SPEED,
    HEAT_NOISE_REL,
    INLET_NOISE_STD,
    MIN_AIR_FLOW,
)
from scripts.one_rack_check import AIR_MASS_FLOW, RACK_POWER_DAY, STEP

MAX_READING_AGE = 9      # steps, 3 periods of a 30 s sensor, after that the sensor is silent
FROZEN_STEPS = 30        # steps, 5 min, a working sensor does not repeat a value for longer
MEMORY_STEPS = 13        # steps, the rack forgets an error after its time constant, 133 s
BLOCK_S = 1800           # s, the fan sensor and the flow meter are compared over 30 min
MAX_FLOW_SPREAD = 0.10   # -, a larger change of their ratio means that one of them is frozen
OLD_READING_ERROR = 0.5  # -, assumption: during a silence load and fan speed can change by half
                         # of their nominal values
OLD_INLET_ERROR = 1.0    # degC, assumption: during a silence inlet air can change by 1 degC


@dataclass(frozen=True)
class ModelInputs:
    """Inputs of model A for every row and the variance of their errors."""

    it_heat: np.ndarray        # W
    air_mass_flow: np.ndarray  # kg/s
    temp_inlet: np.ndarray     # degC
    heat_var: np.ndarray       # W^2
    flow_var: np.ndarray       # (kg/s)^2
    inlet_var: np.ndarray      # degC^2
    age: np.ndarray            # steps, age of the oldest of the three readings


def drop_frozen(values: pd.Series) -> pd.Series:
    """Drop the readings of a sensor that has repeated the same value for more than 5 min."""
    held = values.ffill()
    steps_without_change = held.groupby((held.diff() != 0).cumsum()).cumcount()
    return values.where(steps_without_change <= FROZEN_STEPS)


def hold_last_reading(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Fill the gaps with the last reading and count how many steps old it is."""
    n_readings = values.notna().cumsum()
    if n_readings.iloc[-1] == 0:
        raise ValueError(f"{values.name} has no readings")
    age = values.groupby(n_readings).cumcount()
    age = age.where(n_readings > 0, len(values))  # before the first reading nothing is known
    return values.ffill().bfill().to_numpy(), age.to_numpy()


def drop_false_stops(measurements: pd.DataFrame) -> pd.Series:
    """Drop fan readings of 0 when the flow meter still sees air, then the fan sensor is broken."""
    fan_speed = measurements["fan_speed_meas"]
    metered_flow = measurements["air_mass_flow_meas"].ffill(limit=MAX_READING_AGE)
    return fan_speed.mask((fan_speed == 0) & (metered_flow > MIN_AIR_FLOW * AIR_MASS_FLOW))


def fan_often_repeats(day_1: pd.DataFrame) -> bool:
    """Say whether a repeated value is normal for the fan sensor of this rack.

    Fans with a fixed speed, or a sensor that rounds, repeat a value for hours. This is no fault
    when the flow meter agrees: the air flow divided by the fan speed has to stay the same.
    """
    fan_speed = day_1["fan_speed_meas"]
    is_repeated = fan_speed.notna() & drop_frozen(fan_speed).isna()
    if is_repeated.sum() <= fan_speed.notna().sum() / 2:
        return False
    block = day_1["time_s"] // BLOCK_S
    means = day_1[["air_mass_flow_meas", "fan_speed_meas"]].groupby(block).mean().dropna()
    ratio = means["air_mass_flow_meas"] / means["fan_speed_meas"]
    return ratio.empty or bool(ratio.max() <= (1 + MAX_FLOW_SPREAD) * ratio.min())


def trusted_fan_speed(measurements: pd.DataFrame) -> pd.Series:
    """Drop the fan readings that are wrong for sure.

    The column fan_can_repeat comes from the model version (digital_state.trusted_readings).
    """
    fan_speed = drop_false_stops(measurements)
    if "fan_can_repeat" in measurements and measurements["fan_can_repeat"].iloc[0]:
        return fan_speed
    return drop_frozen(fan_speed)


def doubt_zeros(values: np.ndarray, age: np.ndarray) -> np.ndarray:
    """Return the age, but treat a reading of 0 as old, a broken meter often sends it."""
    return np.where(values == 0, np.maximum(age, MAX_READING_AGE + 1), age)


def error_variance(
    age: np.ndarray, noise: float | np.ndarray, old_error: float
) -> np.ndarray:
    """Variance that the error of a reading adds in one step.

    A held reading repeats the same error, so n steps give n^2 variances and not n.
    That is 1 + 3 + 5 + ..., so 2 * age + 1 in every step, until the rack forgets.
    """
    error = np.where(age <= MAX_READING_AGE, noise, old_error)
    return error**2 * (2 * np.minimum(age, MEMORY_STEPS) + 1)


def prepare_inputs(
    measurements: pd.DataFrame, air_mass_flow: float, inlet_offset: float = 0.0
) -> ModelInputs:
    """Return the model inputs, air_mass_flow is the flow at the nominal fan speed.

    The flow follows the measured fan speed, so the model also works with a controller.
    inlet_offset is added to the inlet sensor to make it agree with the thermometer.

    Raises:
        ValueError: If rows are missing or belong to several racks, every row is one step.
    """
    if (measurements["time_s"].diff().iloc[1:] != STEP).any():
        raise ValueError(f"Need the rows of one rack, one every {STEP} s")
    it_heat, heat_age = hold_last_reading(drop_frozen(measurements["it_heat_meas"]))
    fan_speed, fan_age = hold_last_reading(trusted_fan_speed(measurements))
    temp_inlet, inlet_age = hold_last_reading(drop_frozen(measurements["temp_inlet_meas"]))
    flow = air_mass_flow * fan_speed / FAN_SPEED
    old_heat_error, old_flow_error = OLD_READING_ERROR * np.array([RACK_POWER_DAY, air_mass_flow])
    return ModelInputs(
        it_heat=it_heat,
        air_mass_flow=flow,
        temp_inlet=temp_inlet + inlet_offset,
        heat_var=error_variance(
            doubt_zeros(it_heat, heat_age), HEAT_NOISE_REL * it_heat, old_heat_error
        ),
        flow_var=error_variance(
            doubt_zeros(fan_speed, fan_age), FAN_NOISE_REL * flow, old_flow_error
        ),
        inlet_var=error_variance(inlet_age, INLET_NOISE_STD, OLD_INLET_ERROR),
        age=np.maximum.reduce([heat_age, fan_age, inlet_age]),
    )
