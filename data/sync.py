"""Time synchronization: put raw telemetry on the common 10 s grid."""
import numpy as np
import pandas as pd

from data.telemetry import SENSOR_TIMING
from scripts.one_rack_check import STEP

ONE_STEP_S = STEP - 1e-6  # s, just below one step, so no reading is used twice


def synchronize(
    telemetry: pd.DataFrame,
    correct_delay: bool = True,
    found_delays: dict[str, float] | None = None,
    start_s: float = 0.0,
    rack_ids: np.ndarray | None = None,
) -> pd.DataFrame:
    """Return the measurement table from the data contract, one row per grid step and rack.

    A row holds the readings taken in the 10 s before it, never a future one. Rows without
    a new reading are NaN, so everyone who uses the table knows how old the last one is.
    On live data a row is final only after the longest sensor delay, because late readings
    still have to arrive.

    Args:
        telemetry: Raw telemetry from the data contract.
        correct_delay: False leaves the arrival times as they are, to show what goes wrong.
        found_delays: Delays in s that replace the ones of the data contract, by sensor name,
            for example from estimation/delays.py.
        start_s: First row, to continue a table that ends just before it.
        rack_ids: Racks of that table. Without them the table starts here, with the first
            reading of the power meter of every rack.
    """
    delays = {sensor: timing.delay_s for sensor, timing in SENSOR_TIMING.items()}
    delays.update(found_delays or {})
    grid_s = np.arange(start_s // STEP, telemetry["arrival_s"].max() // STEP + 1) * STEP
    is_new_table = rack_ids is None
    if is_new_table:
        rack_ids = np.sort(telemetry["rack_id"].unique())
    synced = pd.DataFrame({
        "time_s": np.repeat(grid_s, len(rack_ids)),
        "rack_id": np.tile(rack_ids, len(grid_s)),
    })
    for sensor in SENSOR_TIMING:
        messages = telemetry[telemetry["sensor"] == sensor]
        delay_s = delays[sensor] if correct_delay else 0.0
        readings = pd.DataFrame({
            "time_s": messages["arrival_s"] - delay_s,
            "rack_id": messages["rack_id"],
            sensor: messages["value"],
        }).sort_values("time_s")
        synced = pd.merge_asof(
            synced, readings, on="time_s", by="rack_id", tolerance=ONE_STEP_S
        )
    synced["sensor_ok"] = synced["temp_return_meas"].notna().astype(int)
    if not is_new_table:
        return synced
    has_heat = synced["it_heat_meas"].notna()
    has_started = has_heat.groupby(synced["rack_id"]).cummax()  # nothing to estimate before
    return synced[has_started].reset_index(drop=True)
