"""Time synchronization: put raw telemetry of one rack on the common 10 s grid."""
import numpy as np
import pandas as pd

from data.generate import RACK_ID
from data.telemetry import SENSOR_TIMING
from scripts.one_rack_check import STEP

HOLD_PERIODS = 3  # a reading is kept for at most 3 sensor periods, then the value is NaN
ONE_STEP_S = STEP - 1e-6  # s, just below one step, so no reading is used twice


def synchronize(telemetry: pd.DataFrame, correct_delay: bool = True) -> pd.DataFrame:
    """Return the measurement table from the data contract, one row per grid step.

    Every row uses only readings taken before it. On live data a row is final only after
    the longest sensor delay, because late readings still have to arrive.
    """
    last_step = telemetry["arrival_s"].max() // STEP
    synced = pd.DataFrame({"time_s": np.arange(0, last_step + 1) * STEP, "rack_id": RACK_ID})
    for sensor, timing in SENSOR_TIMING.items():
        stream = telemetry.loc[telemetry["sensor"] == sensor, ["arrival_s", "value"]]
        delay_s = timing.delay_s if correct_delay else 0.0
        stream = pd.DataFrame({
            "time_s": stream["arrival_s"] - delay_s,
            sensor: stream["value"],
        }).sort_values("time_s")
        # The Kalman filter must see each temperature reading once, so it is never held
        is_filter_input = sensor == "temp_return_meas"
        hold_s = ONE_STEP_S if is_filter_input else HOLD_PERIODS * timing.period_s
        synced = pd.merge_asof(synced, stream, on="time_s", tolerance=float(hold_s))
    synced["sensor_ok"] = synced["temp_return_meas"].notna().astype(int)
    has_started = synced["it_heat_meas"].notna().cummax()  # nothing to estimate before that
    return synced[has_started].reset_index(drop=True)
