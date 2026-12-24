"""Generate synthetic rack data: the truth and noisy, incomplete measurements."""
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from model.cooling import RACK_M_DOT_MAX
from model.simulation import run_simulation_list_mode
from scripts.one_rack_check import (
    AIR_MASS_FLOW,
    HEAT_CAPACITANCE,
    N_DAYS,
    RACK_POWER_DAY,
    RACK_POWER_NIGHT,
    RACK_TEMP_NIGHT,
    STEP,
    TEMP_SUPPLY,
)

logger = logging.getLogger(__name__)

RACK_ID = 1
# Sensor assumptions (see docs/data_contract.md)
SEED = 42
TEMP_NOISE_STD = 0.5        # degC
HEAT_NOISE_REL = 0.03       # -, 3 % of the true IT heat
MISSING_RATE = 0.05         # -, share of random missing temperature readings
FAILURE_START_S = 7.5 * 3600  # s, sensor failure on day 1, 7:30
FAILURE_END_S = 8.5 * 3600    # s, 8:30
SUPPLY_NOISE_STD = 0.2      # degC
FLOW_NOISE_REL = 0.05       # -, 5 % of the true air flow
POWER_NOISE_REL = 0.02      # -, 2 % of the true cooling power
FAN_NOISE_REL = 0.01        # -, 1 % of the true fan speed

# A clean rack moves air in proportion to the fan speed, 1 = full speed
FAN_SPEED = AIR_MASS_FLOW / RACK_M_DOT_MAX

OUTPUT_DIR = Path("data/generated")


def simulate_truth(
    heat_capacitance: float = HEAT_CAPACITANCE, air_mass_flow: float = AIR_MASS_FLOW
) -> pd.DataFrame:
    """Run model A for one rack and return the true values, one row per step."""
    time_s = np.arange(0, N_DAYS * 24 * 3600, STEP)
    hour_of_day = time_s / 3600 % 24
    is_day = (hour_of_day >= 8) & (hour_of_day < 20)
    it_heat = np.where(is_day, RACK_POWER_DAY, RACK_POWER_NIGHT)
    temp_outside = 15 + 7 * np.sin(2 * np.pi * (time_s - 9 * 3600) / 86400)

    temp_return, cooling_power = run_simulation_list_mode(
        RACK_TEMP_NIGHT, temp_outside.tolist(), TEMP_SUPPLY, it_heat.tolist(),
        air_mass_flow, heat_capacitance, STEP,
    )
    return pd.DataFrame({
        "time_s": time_s,
        "rack_id": RACK_ID,
        "it_heat": it_heat,
        "temp_return": temp_return[:-1],  # N + 1 values, drop the last one
        "temp_outside": temp_outside,
        "temp_supply": float(TEMP_SUPPLY),
        "air_mass_flow": air_mass_flow,
        "cooling_power": cooling_power,
        "fan_speed": FAN_SPEED,
    })


def add_sensor_faults(truth: pd.DataFrame) -> pd.DataFrame:
    """Turn true values into measurements with noise, gaps and one failure."""
    rng = np.random.default_rng(SEED)
    n_rows = len(truth)

    it_heat_meas = truth["it_heat"] * (1 + rng.normal(0, HEAT_NOISE_REL, n_rows))
    temp_return_meas = truth["temp_return"] + rng.normal(0, TEMP_NOISE_STD, n_rows)

    is_missing = rng.random(n_rows) < MISSING_RATE
    is_failure = (truth["time_s"] >= FAILURE_START_S) & (truth["time_s"] < FAILURE_END_S)
    sensor_ok = ~(is_missing | is_failure)

    def with_relative_noise(column: str, noise_rel: float) -> pd.Series:
        return truth[column] * (1 + rng.normal(0, noise_rel, n_rows))

    return pd.DataFrame({
        "time_s": truth["time_s"],
        "rack_id": truth["rack_id"],
        "it_heat_meas": it_heat_meas,
        "temp_return_meas": temp_return_meas.where(sensor_ok),  # NaN when not ok
        "temp_outside_meas": truth["temp_outside"],
        "sensor_ok": sensor_ok.astype(int),
        "temp_supply_meas": truth["temp_supply"] + rng.normal(0, SUPPLY_NOISE_STD, n_rows),
        "air_mass_flow_meas": with_relative_noise("air_mass_flow", FLOW_NOISE_REL),
        "cooling_power_meas": with_relative_noise("cooling_power", POWER_NOISE_REL),
        "fan_speed_meas": with_relative_noise("fan_speed", FAN_NOISE_REL),
    })


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    truth = simulate_truth()
    measurements = add_sensor_faults(truth)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    truth.to_csv(OUTPUT_DIR / "truth.csv", index=False)
    measurements.to_csv(OUTPUT_DIR / "measurements.csv", index=False)

    temp_error = measurements["temp_return_meas"] - truth["temp_return"]
    logger.info("Rows: %d", len(measurements))
    logger.info("Missing readings: %d", (measurements["sensor_ok"] == 0).sum())
    logger.info("Temperature noise std: %.2f degC", temp_error.std())
