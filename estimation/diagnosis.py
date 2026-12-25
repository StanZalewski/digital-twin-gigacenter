"""Find the cause of an alarm: every cause leaves a different trace on the other sensors."""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from estimation.calibrate import calibrate
from estimation.drift import metered_flow
from estimation.inputs import MAX_READING_AGE
from estimation.model_version import ModelVersion
from estimation.server import cold_server, degrees_per_watt, rescale_server
from scripts.one_rack_check import STEP

# Witnesses are the sensors that the filter does not use, so they can judge it
SERVER = "server thermometer"
WITNESSES = np.array(["flow meter", "supply air sensor", SERVER])
FLOW_CHANGE = "air flow changed"  # the only cause that is not a broken sensor
WRONG_THERMOMETER = "thermometer is wrong"
WRONG_MODEL = "the model does not fit this load"
# How far a witness can be from a correct prediction in 30 min of data, 1 standard deviation.
# It is more than the noise of a mean, because the model does not know everything
FLOW_ERROR = 0.01    # -, relative
INLET_ERROR = 0.15   # degC
SERVER_ERROR = 0.3   # degC

MAX_CONTRADICTION = 9.0  # -, 3 deviations squared, so one strange witness does not decide alone
MIN_ADVANTAGE = 4.0      # -, 2 deviations squared, a smaller difference is no evidence
# Heat that no meter sees moves the model by 0.3 to 0.45 degC when the load is new for the twin
MODEL_ERROR = 0.5        # degC, a smaller error of the thermometer can also be the model

CHECK_START_S = 4 * 3600  # s, the witnesses are checked from 4 h
CHECK_END_S = 2 * 3600    # s, to 2 h before the alarm, a small fault can be 1 h older than it
MAX_DISTANCE = 5.0        # -, deviations, a slow change gives an alarm before it gets so far


@dataclass(frozen=True)
class Cause:
    """A possible explanation of an alarm."""

    name: str
    reaction: str
    model: ModelVersion      # used from now on if this is the cause
    heat_scale: float = 1.0  # -, true heat divided by the reading of the power meter


def list_causes(window: pd.DataFrame, new: ModelVersion, healthy: ModelVersion) -> list[Cause]:
    """Return all known causes, each of them explains what the thermometer shows."""
    flow = calibrate(window, new.heat_capacitance, inlet_offset=new.inlet_offset).air_mass_flow
    offset = calibrate(window, new.heat_capacitance, new.air_mass_flow).inlet_offset
    # Counted from day 1, because small changes can add up unnoticed
    total_flow = flow / healthy.air_mass_flow - 1
    total_offset = offset - healthy.inlet_offset
    has_power_meter = window["power_meter"].notna().any()
    heat_sensor = "power meter" if has_power_meter else SERVER
    return [
        Cause(FLOW_CHANGE, f"{total_flow:+.0%} since day 1", replace(new, air_mass_flow=flow)),
        Cause("inlet sensor is wrong", f"corrected by {total_offset:+.1f} degC since day 1",
              replace(new, inlet_offset=offset)),
        # 10 % less heat changes the temperature like 10 % more air
        Cause(f"{heat_sensor} is wrong", "not used any more",
              replace(new, uses_power_meter=False), heat_scale=new.air_mass_flow / flow),
        Cause(WRONG_THERMOMETER, "not used any more",
              replace(new, uses_thermometer=False, thermometer_offset=offset - new.inlet_offset)),
    ]


def witness_distances(readings: pd.DataFrame, cause: Cause, meter_scale: float) -> np.ndarray:
    """Say how far every witness is from what the cause predicts.

    The result is in standard deviations and NaN for a silent witness.
    """
    model = cause.model
    flow_seen = meter_scale * metered_flow(readings)
    offset_seen = (readings["temp_inlet_calc"] - readings["temp_inlet_meas"]).dropna().median()
    heat = cause.heat_scale * readings["power_meter"].ffill(limit=MAX_READING_AGE)
    server_temp = cold_server(readings, model) + degrees_per_watt(readings, model) * heat
    server_error = (readings["temp_server_meas"] - server_temp).dropna().median()
    return np.array([
        (flow_seen / model.air_mass_flow - 1) / FLOW_ERROR,
        (offset_seen - model.inlet_offset) / INLET_ERROR,
        server_error / SERVER_ERROR,
    ])


def find_unreliable(
    rack: pd.DataFrame, alarm_s: float, model: ModelVersion, meter_scale: float
) -> np.ndarray:
    """Return True for every witness that was already wrong when all the other sensors agreed."""
    start_s = max(model.valid_from_s, alarm_s - CHECK_START_S)
    is_before = rack["time_s"].between(start_s, alarm_s - CHECK_END_S)
    no_change = Cause("nothing changed", "", model)
    return np.abs(witness_distances(rack[is_before], no_change, meter_scale)) > MAX_DISTANCE


def explain_alarm(
    rack: pd.DataFrame,
    window: pd.DataFrame,
    alarm_s: float,
    versions: list[ModelVersion],
    meter_scale: float,
) -> ModelVersion:
    """Return the next model version, for the cause that fits the witnesses best.

    When several causes fit, nobody can tell them apart. Then the model works without the
    thermometer and its margin covers all of them.
    """
    healthy, old = versions[1], versions[-1]
    valid_from_s = float(window["time_s"].iloc[-1] + STEP)
    new = replace(old, version=old.version + 1, valid_from_s=valid_from_s)
    alarm = f"alarm at {alarm_s / 3600:.2f} h"
    if window["temp_return_meas"].nunique() == 1:
        reason = f"thermometer is frozen, not used any more, {alarm}"
        return replace(new, uses_thermometer=False, thermometer_offset=np.nan, reason=reason)

    is_unreliable = find_unreliable(rack, alarm_s, old, meter_scale)
    ignored = WITNESSES[is_unreliable].tolist()
    alarm += "".join(f", {name} ignored" for name in ignored)
    causes = list_causes(window, new, healthy)
    distances = np.array([witness_distances(window, cause, meter_scale) for cause in causes])
    contradictions = np.minimum(distances[:, ~is_unreliable] ** 2, MAX_CONTRADICTION)
    against = np.nansum(contradictions, axis=1)  # a silent witness says nothing
    fitting = [causes[i] for i in np.flatnonzero(against < against.min() + MIN_ADVANTAGE)]
    names = [cause.name for cause in fitting]
    if names == [WRONG_THERMOMETER] and abs(fitting[0].model.thermometer_offset) < MODEL_ERROR:
        names.append(WRONG_MODEL)  # no witness sees either of them, only a large error is clear
    if len(names) == 1:
        cause = fitting[0]
        use_server = cause.name == FLOW_CHANGE and SERVER not in ignored
        model = rescale_server(window, cause.model) if use_server else cause.model
        return replace(model, reason=f"{cause.name}, {cause.reaction}, {alarm}")
    reason = f"cannot tell: {' or '.join(names)}, {alarm}"
    return replace(new, uses_thermometer=False, knows_cause=False, reason=reason)
