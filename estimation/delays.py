"""Find the delay of a sensor from the data, when nobody knows it.

Only a changing signal shows when it was measured. After a load step the thermometer has to follow
the power meter in the way that model A describes, so everything that comes later is a delay. The
power meter is the clock, the delay is relative to it. The other sensors are used only as means or
medians over 10 min or more, so their delays do not matter (docs/time_sync.md).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from data.generate import FAN_SPEED, TEMP_NOISE_STD
from estimation.calibrate import LOWER_LIMITS, UPPER_LIMITS, simulate_rack, smooth
from estimation.inputs import ModelInputs
from scripts.one_rack_check import AIR_MASS_FLOW, HEAT_CAPACITANCE, STEP

DELAY_UNIT_S = 10.0      # s, so the delay has a similar size as the other fitted values
MAX_DELAY_S = 120.0      # s, the search goes from minus to plus this value
MAX_GAP_S = 90.0         # s, the inputs are unknown when their nearest reading is further away
RECOVERY_S = 600.0       # s, the effect of an unknown input is gone after that


@dataclass(frozen=True)
class Delay:
    """How much later a sensor shows a change than the power meter."""

    delay_s: float
    delay_error_s: float  # standard deviation


def messages_of(telemetry: pd.DataFrame, sensor: str) -> pd.DataFrame:
    """Return arrival_s and value of one sensor.

    Raises:
        ValueError: If the telemetry holds several racks or no message of this sensor.
    """
    if telemetry["rack_id"].nunique() != 1:
        raise ValueError("Need the telemetry of one rack")
    messages = telemetry.loc[telemetry["sensor"] == sensor, ["arrival_s", "value"]]
    if messages.empty:
        raise ValueError(f"No messages of {sensor}")
    return messages.sort_values("arrival_s", ignore_index=True)


def nearest_value(messages: pd.DataFrame, times_s: np.ndarray) -> np.ndarray:
    """Return the value measured closest to every time.

    A load step happens somewhere between two readings, so on average in the middle.
    """
    arrivals = messages["arrival_s"].to_numpy()
    middles = (arrivals[1:] + arrivals[:-1]) / 2
    return messages["value"].to_numpy()[np.searchsorted(middles, times_s)]


def find_thermometer_delay(telemetry: pd.DataFrame) -> Delay:
    """Fit model A together with the delay of the return air thermometer.

    The delay and C both make the temperature react later, so they are fitted together. The delay
    moves the whole curve and C changes its shape, which needs several load steps to be seen.
    """
    heat = messages_of(telemetry, "it_heat_meas")
    thermometer = messages_of(telemetry, "temp_return_meas")
    grid_s = np.arange(heat["arrival_s"].iloc[0], heat["arrival_s"].iloc[-1], STEP)
    signals = {}
    for sensor in ("it_heat_meas", "temp_inlet_meas", "fan_speed_meas"):
        messages = messages_of(telemetry, sensor)
        signals[sensor] = nearest_value(messages.assign(value=smooth(messages["value"])), grid_s)
    unused = np.zeros(len(grid_s))
    inputs = ModelInputs(
        it_heat=signals["it_heat_meas"],
        air_mass_flow=AIR_MASS_FLOW * signals["fan_speed_meas"] / FAN_SPEED,
        temp_inlet=signals["temp_inlet_meas"],
        heat_var=unused, flow_var=unused, inlet_var=unused, age=unused,
    )
    # Readings soon after a gap of the power meter compare the model with a guessed load
    gap_ends = heat["arrival_s"][heat["arrival_s"].diff() > MAX_GAP_S].to_numpy()
    arrivals = thermometer["arrival_s"].to_numpy()
    since_gap = arrivals - np.append(-np.inf, gap_ends)[np.searchsorted(gap_ends, arrivals)]
    margin = grid_s[0] + MAX_DELAY_S, grid_s[-1] - MAX_DELAY_S
    is_used = (since_gap > RECOVERY_S) & (arrivals > margin[0]) & (arrivals < margin[1])
    arrivals, readings = arrivals[is_used], thermometer["value"].to_numpy()[is_used]

    def residuals(guess: np.ndarray) -> np.ndarray:
        temp_start, flow_scale, offset, c_scale, delay = guess
        temps = simulate_rack(inputs, c_scale * HEAT_CAPACITANCE, flow_scale, temp_start)
        seen = np.interp(arrivals - delay * DELAY_UNIT_S, grid_s, temps) + offset
        return (seen - readings) / TEMP_NOISE_STD

    limit = MAX_DELAY_S / DELAY_UNIT_S
    fit = least_squares(
        residuals, x0=[np.median(readings[:5]), 1.0, 0.0, 1.0, 0.0], loss="soft_l1",
        bounds=(np.append(LOWER_LIMITS, -limit), np.append(UPPER_LIMITS, limit)),
        diff_step=1e-3,
    )
    information = fit.jac.T @ fit.jac + 1e-9 * np.eye(len(fit.x))  # never singular
    error = np.sqrt(np.linalg.inv(information)[-1, -1])
    return Delay(float(fit.x[-1] * DELAY_UNIT_S), float(error * DELAY_UNIT_S))
