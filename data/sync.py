"""Time synchronization: put raw telemetry on the common 10 s grid."""
import numpy as np
import pandas as pd

from data.telemetry import SENSOR_TIMING
from scripts.one_rack_check import STEP

ONE_STEP_S = STEP - 1e-6  # s, just below one step, so no reading is used twice


def synchronize(telemetry: pd.DataFrame, correct_delay: bool = True) -> pd.DataFrame:
    """Return the measurement table from the data contract, one row per grid step and rack.

    A row holds the readings taken in the 10 s before it, never a future one. Rows without
    a new reading are NaN, so everyone who uses the table knows how old the last one is.
    On live data a row is final only after the longest sensor delay, because late readings
    still have to arrive.
    """
    grid_s = np.arange(0, telemetry["arrival_s"].max() // STEP + 1) * STEP
    rack_ids = np.sort(telemetry["rack_id"].unique())
    synced = pd.DataFrame({
        "time_s": np.repeat(grid_s, len(rack_ids)),
        "rack_id": np.tile(rack_ids, len(grid_s)),
    })
    for sensor, timing in SENSOR_TIMING.items():
        messages = telemetry[telemetry["sensor"] == sensor]
        delay_s = timing.delay_s if correct_delay else 0.0
        readings = pd.DataFrame({
            "time_s": messages["arrival_s"] - delay_s,
            "rack_id": messages["rack_id"],
            sensor: messages["value"],
        }).sort_values("time_s")
        synced = pd.merge_asof(
            synced, readings, on="time_s", by="rack_id", tolerance=ONE_STEP_S
        )
    synced["sensor_ok"] = synced["temp_return_meas"].notna().astype(int)
    has_heat = synced["it_heat_meas"].notna()
    has_started = has_heat.groupby(synced["rack_id"]).cummax()  # nothing to estimate before
    return synced[has_started].reset_index(drop=True)
