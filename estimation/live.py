"""Update the digital state with new rows only, so an update costs the same on day 2 and day 30.

A rack forgets its past: of an error that is 8 h old nothing is left. So the twin keeps only the
last hours of measurements, repeats the filter on them and gives out the new rows. The functions
are the same as in digital_state.py, and tests check that the results are the same too.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from estimation.calibrate import SECONDS_PER_DAY
from estimation.coupling import Coupling, calculate_inlet, calibrate_coupling
from estimation.digital_state import (
    RECOVERY_SPAN_S,
    calibrate_first_day,
    estimate_rack,
    heat_at_alarm,
    is_asking_over,
    last_disagreement,
    react_to_alarms,
    run_digital_state,
    trust_again,
)
from estimation.drift import metered_flow
from estimation.model_version import ModelVersion
from scripts.one_rack_check import STEP

# The witnesses are checked up to 4 h before an alarm, the alarm needs 1.5 h of residuals and
# the filter some time to forget how it was started
KEPT_S = 8 * 3600
INLET_ROWS = 6  # steps, calculate_inlet uses the median of 3 readings


@dataclass
class LiveRack:
    """What the twin remembers about one rack between two updates."""

    rows: pd.DataFrame       # last measurements, with temp_inlet_calc
    versions: list[ModelVersion]
    meter_scale: float       # -, air flow of the model divided by the flow meter on day 1
    checked_s: float         # s, there is no new alarm before this time
    disagreement: float = 0.0  # degC, last known value before the first row
    # Time in s and heat in W of the alarm that has dropped the thermometer for good
    dropped_at: tuple[float, float] | None = None


def cut_rows(rows: pd.DataFrame, start_s: float) -> pd.DataFrame:
    """Drop the rows before start_s, but keep the last reading of every sensor in the first row."""
    is_kept = rows["time_s"] >= start_s
    if is_kept.all():
        return rows
    kept = rows[is_kept].copy()
    first = kept.index[0]
    kept.loc[first] = rows.loc[:first].ffill().iloc[-1]
    return kept.astype(rows.dtypes)


class LiveTwin:
    """Digital state that grows with every update.

    Every update has to bring the next rows of the measurement table, for all racks and without
    a gap, as data/replay.py gives them.
    """

    def __init__(self) -> None:
        self.day_1: pd.DataFrame | None = None  # rows of day 1 until it is complete
        self.racks: dict[int, LiveRack] = {}
        self.coupling: Coupling | None = None
        self.last_rows: pd.DataFrame | None = None  # last rows of all racks

    @property
    def versions(self) -> list[ModelVersion]:
        """Log of all model versions, rack after rack."""
        return [version for rack in self.racks.values() for version in rack.versions]

    def update(self, new_rows: pd.DataFrame) -> pd.DataFrame:
        """Return the digital state of the new rows, final values that never change later."""
        if self.racks:
            return self._follow(new_rows)
        table = new_rows if self.day_1 is None else pd.concat([self.day_1, new_rows])
        table = table.reset_index(drop=True)
        is_new = np.arange(len(table)) >= len(table) - len(new_rows)
        is_day_1 = table["time_s"] < SECONDS_PER_DAY
        if table["time_s"].iloc[-1] < SECONDS_PER_DAY:
            self.day_1 = table
            return run_digital_state(table)[0][is_new].reset_index(drop=True)
        day_1, later = table[is_day_1], table[~is_day_1]
        first_state = run_digital_state(day_1)[0][is_new[is_day_1]]
        self._learn(day_1)
        self.day_1 = None
        return pd.concat([first_state, self._follow(later)], ignore_index=True)

    def _learn(self, day_1: pd.DataFrame) -> None:
        """Calibrate the coupling and every rack at the end of day 1."""
        try:
            self.coupling = calibrate_coupling(day_1)
            temp_inlet_calc = calculate_inlet(day_1, self.coupling)
        except ValueError:
            temp_inlet_calc = np.nan  # the inlet sensors have no witness
        for rack_id, rows in day_1.assign(temp_inlet_calc=temp_inlet_calc).groupby("rack_id"):
            versions = calibrate_first_day(rows)
            model = versions[-1]
            meter_scale = model.air_mass_flow / metered_flow(rows)
            rows = rows.assign(temp_inlet_calc=rows["temp_inlet_calc"] + model.inlet_offset)
            rows = cut_rows(rows, SECONDS_PER_DAY - KEPT_S)
            self.racks[rack_id] = LiveRack(rows, versions, meter_scale, model.valid_from_s)
        self.last_rows = cut_all(day_1)

    def _follow(self, new_rows: pd.DataFrame) -> pd.DataFrame:
        """Filter the new rows and react to alarms."""
        table = pd.concat([self.last_rows, new_rows], ignore_index=True)
        table["temp_inlet_calc"] = (
            np.nan if self.coupling is None else calculate_inlet(table, self.coupling))
        self.last_rows = cut_all(table.drop(columns="temp_inlet_calc"))
        is_new = table["time_s"] >= new_rows["time_s"].iloc[0]
        states = [self._follow_rack(self.racks[rack_id], rows)
                  for rack_id, rows in table[is_new].groupby("rack_id")]
        return pd.concat(states).sort_index().reset_index(drop=True)

    def _follow_rack(self, rack: LiveRack, new_rows: pd.DataFrame) -> pd.DataFrame:
        """Return the state of the new rows of one rack and forget the rows that are too old."""
        offset = rack.versions[1].inlet_offset
        new_rows = new_rows.assign(temp_inlet_calc=new_rows["temp_inlet_calc"] + offset)
        rows = pd.concat([rack.rows.set_axis(-1 - np.arange(len(rack.rows))[::-1]), new_rows])
        rack.versions, alarm_s = react_to_alarms(
            rows, self._answered(rack, rows), rack.meter_scale, rack.checked_s)
        if alarm_s is not None and is_asking_over(rows, alarm_s, rack.versions):
            rack.dropped_at = alarm_s, heat_at_alarm(rows, alarm_s, rack.versions[-1])

        in_use = [version for version, following in zip(rack.versions, [*rack.versions[1:], None])
                  if following is None or following.valid_from_s > rows["time_s"].iloc[0]]
        state = estimate_rack(rows, in_use, rack.disagreement)
        end_s = rows["time_s"].iloc[-1] + STEP
        if alarm_s is None and rack.versions[-1].uses_thermometer:
            rack.checked_s = max(rack.checked_s, end_s)
        start_s = rack.checked_s - KEPT_S
        if rack.dropped_at is not None:  # only a recovered thermometer can still change something
            rack.checked_s = max(rack.checked_s, end_s)
            start_s = rack.checked_s - KEPT_S - RECOVERY_SPAN_S
        disagreement = last_disagreement(rows, state["temp_return_est"], rack.disagreement)
        rack.disagreement = float(disagreement[rows["time_s"] >= start_s].iloc[0])
        rack.rows = cut_rows(rows, start_s)
        return state.loc[new_rows.index]

    @staticmethod
    def _answered(rack: LiveRack, rows: pd.DataFrame) -> list[ModelVersion]:
        """Return the versions that are final, and use a dropped thermometer that fits again."""
        versions = settled(rack.versions, rack.checked_s)
        if rack.dropped_at is None:
            return versions
        alarm_s, alarm_heat = rack.dropped_at
        recovery = trust_again(rows, alarm_s, versions[-1], alarm_heat)
        if recovery is None:
            return versions
        rack.dropped_at = None
        rack.checked_s = recovery.valid_from_s
        return [*versions, recovery]


def settled(versions: list[ModelVersion], checked_s: float) -> list[ModelVersion]:
    """Drop the answers to an alarm that is still open, new data can add better ones."""
    return [version for version in versions if version.valid_from_s <= checked_s]


def cut_all(table: pd.DataFrame) -> pd.DataFrame:
    """Return the last rows of all racks that calculate_inlet needs for the next update."""
    start_s = table["time_s"].iloc[-1] - (INLET_ROWS - 1) * STEP
    parts = [cut_rows(rows, start_s) for _, rows in table.groupby("rack_id")]
    return pd.concat(parts).sort_index()
