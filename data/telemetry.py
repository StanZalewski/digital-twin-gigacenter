"""Raw telemetry: every sensor sends data with its own period and delay."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from data.generate import SEED

MAX_JITTER_S = 3.0  # s, assumption: readings are taken up to 3 s late


@dataclass(frozen=True)
class SensorTiming:
    """How often a sensor measures and how late its reading arrives."""

    period_s: int
    delay_s: float


# Assumptions (see docs/data_contract.md)
SENSOR_TIMING = {
    "it_heat_meas": SensorTiming(period_s=30, delay_s=5),
    "temp_return_meas": SensorTiming(period_s=10, delay_s=20),
    "temp_outside_meas": SensorTiming(period_s=300, delay_s=60),
    "temp_supply_meas": SensorTiming(period_s=30, delay_s=20),
    "air_mass_flow_meas": SensorTiming(period_s=30, delay_s=10),
    "cooling_power_meas": SensorTiming(period_s=60, delay_s=5),
    "fan_speed_meas": SensorTiming(period_s=10, delay_s=5),
    "temp_inlet_meas": SensorTiming(period_s=30, delay_s=20),
    "temp_server_meas": SensorTiming(period_s=30, delay_s=20),
}


def make_raw_telemetry(measurements: pd.DataFrame) -> pd.DataFrame:
    """Split the measurement table into single messages, sorted by arrival time."""
    rng = np.random.default_rng([SEED, 1])  # own stream, so jitter does not repeat the noise
    streams = []
    for sensor, timing in SENSOR_TIMING.items():
        sampled = measurements[measurements["time_s"] % timing.period_s == 0]
        jitter_s = rng.uniform(0, MAX_JITTER_S, len(sampled))
        streams.append(pd.DataFrame({
            "arrival_s": sampled["time_s"] + jitter_s + timing.delay_s,
            "rack_id": sampled["rack_id"],
            "sensor": sensor,
            "value": sampled[sensor],
        }))
    telemetry = pd.concat(streams).dropna(subset="value")  # a missing reading is not sent
    return telemetry.sort_values("arrival_s", ignore_index=True)
