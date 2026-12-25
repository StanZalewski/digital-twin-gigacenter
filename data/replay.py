"""Offline replay: give the saved telemetry to the twin bit by bit, as if it came live."""
import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from data.sync import synchronize
from data.telemetry import MAX_JITTER_S, SENSOR_TIMING
from scripts.one_rack_check import STEP

logger = logging.getLogger(__name__)

TELEMETRY_COLUMNS = ["arrival_s", "rack_id", "sensor", "value"]
LATEST_START_S = 3600  # s, later the first day would be too short for the calibration
# Median of a run in the units of the data contract, wide enough for every air cooled rack.
# Cooling power is not here, in winter it is almost 0.
USUAL_MEDIAN = {
    "it_heat_meas": (200, 200_000),   # W, not kW
    "temp_return_meas": (10, 60),     # degC, not degF or K
    "temp_outside_meas": (-40, 45),
    "temp_supply_meas": (10, 45),
    "temp_inlet_meas": (10, 45),
    "temp_server_meas": (10, 100),
    "air_mass_flow_meas": (0.05, 30),  # kg/s, not m3/h
    "fan_speed_meas": (0.05, 1.5),     # -, not %
}
# After this time nothing new can come for a row, so its values are final
LONGEST_DELAY_S = max(timing.delay_s for timing in SENSOR_TIMING.values()) + MAX_JITTER_S


def read_telemetry(path: Path) -> pd.DataFrame:
    """Read raw telemetry from a CSV file and check it.

    Raises:
        ValueError: If a column is missing, no message comes from a known sensor, a rack has no
            power meter, or the time does not start with the run.
    """
    telemetry = pd.read_csv(path)
    missing = set(TELEMETRY_COLUMNS) - set(telemetry.columns)
    if missing:
        raise ValueError(f"{path} has no column {', '.join(sorted(missing))}")
    is_known = telemetry["sensor"].isin(SENSOR_TIMING)
    if not is_known.any():
        raise ValueError(f"{path} has no messages from the sensors of the data contract")
    messages = telemetry.loc[is_known, TELEMETRY_COLUMNS].dropna()
    # One "ERR" in the file must not stop the twin, it is a reading that never came
    values = pd.to_numeric(messages["value"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if values.isna().any():
        logger.warning("%d messages without a number are skipped", values.isna().sum())
    messages = messages.assign(value=values).dropna()
    metered = messages.loc[messages["sensor"] == "it_heat_meas", "rack_id"]
    unmetered = set(messages["rack_id"]) - set(metered)
    if unmetered:
        raise ValueError(f"{path} has no power meter (it_heat_meas) for rack {sorted(unmetered)}")
    if messages["arrival_s"].min() > LATEST_START_S:
        raise ValueError(f"{path} must count arrival_s from the start of the run, "
                         f"but its first message is at {messages['arrival_s'].min():.0f} s")
    warn_about_units(messages)
    return messages.sort_values("arrival_s", ignore_index=True)


def warn_about_units(messages: pd.DataFrame) -> None:
    """Warn when a sensor seems to use another unit, the calibration would hide the mistake."""
    medians = messages.groupby(["rack_id", "sensor"])["value"].median()
    for (rack_id, sensor), median in medians.items():
        low, high = USUAL_MEDIAN.get(sensor, (-np.inf, np.inf))
        if not low <= median <= high:
            logger.warning("Rack %s: the median of %s is %.4g, usual is %g to %g, check its unit",
                           rack_id, sensor, median, low, high)


def replay(telemetry: pd.DataFrame, every_s: float) -> Iterator[tuple[float, pd.DataFrame]]:
    """Return the time now and the new rows of the measurement table, again and again.

    Only messages that have already arrived are used. The newest rows wait until late readings
    can no longer change them, so a row never changes later. Old messages are not read again.
    The first rows decide which racks the run has, a rack that starts later is skipped.
    """
    arrival_s = telemetry["arrival_s"].to_numpy()  # sorted by read_telemetry
    now_s, next_s, rack_ids = 0.0, 0.0, None
    while now_s < arrival_s[-1]:
        now_s = min(now_s + every_s, arrival_s[-1])
        # A row uses readings from the 10 s before it, so nothing older is needed
        first, last = np.searchsorted(arrival_s, [next_s - STEP, now_s], side="right")
        if first == last:
            continue
        table = synchronize(telemetry[first:last], start_s=next_s, rack_ids=rack_ids)
        new_rows = table[table["time_s"] <= now_s - LONGEST_DELAY_S].reset_index(drop=True)
        if not new_rows.empty:
            yield now_s, new_rows
            next_s = new_rows["time_s"].iloc[-1] + STEP
            if rack_ids is None:
                rack_ids = np.sort(new_rows["rack_id"].unique())
                late = sorted(set(telemetry["rack_id"]) - set(rack_ids))
                if late:
                    logger.warning("Rack %s starts after the first update and is skipped", late)
