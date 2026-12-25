"""Digital state: temperature estimate of every rack plus a log of every model version used."""
import logging
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from data.generate import OUTPUT_DIR, add_sensor_faults
from data.racks import coupling_matrix, simulate_racks
from estimation.calibrate import SECONDS_PER_DAY, calibrate
from estimation.coupling import calculate_inlet, calibrate_coupling
from estimation.diagnosis import explain_alarm
from estimation.drift import (
    DRIFT_WINDOW,
    collect_window,
    detect_drift,
    metered_flow,
    typical_residual,
)
from estimation.inputs import MAX_READING_AGE, drop_frozen, fan_often_repeats
from estimation.kalman import log_error, run_kalman_filter
from estimation.model_version import ModelVersion
from estimation.server import calibrate_server, heat_from_server
from scripts.one_rack_check import AIR_MASS_FLOW, HEAT_CAPACITANCE, STEP

logger = logging.getLogger(__name__)

MAX_C_ERROR = 0.10  # -, a less certain C is not used
RETRY_S = 3 * 3600  # s, how long to wait before asking again about an unclear alarm
ASKING_S = 3 * 24 * 3600   # s, after that new data will not make the answer clearer
RECOVERY_ROWS = 720        # samples, 2 h of agreement before a dropped thermometer is used again
RECOVERY_THRESHOLD = 0.15  # degC, largest median residual during that time, below an alarm
RECOVERY_SPAN_S = 24 * 3600  # s, the 2 h have to fit in one day, older agreement does not count
SIMILAR_LOAD = 0.9         # -, share of the load at the alarm, a fault shows less at a lower load


def calibrate_first_day(day_1: pd.DataFrame) -> list[ModelVersion]:
    """Return the assumed parameters of one rack and the ones found on day 1.

    The second version is missing until day 1 ends. When the sensors did not work on that day,
    it repeats the assumptions, so the twin runs anyway and the log says why.
    """
    assumed = ModelVersion(
        rack_id=int(day_1["rack_id"].iloc[0]), version=1, valid_from_s=0.0,
        heat_capacitance=HEAT_CAPACITANCE, air_mass_flow=AIR_MASS_FLOW, inlet_offset=0.0,
        # The server is not known before day 1 ends
        server_offset=np.nan, server_resistance=np.nan, server_exponent=np.nan,
        thermometer_offset=0.0, uses_thermometer=True, uses_power_meter=True, fan_can_repeat=False,
        knows_cause=True, reason="initial assumptions",
    )
    if day_1["time_s"].iloc[-1] < SECONDS_PER_DAY - STEP:
        return [assumed]
    first_day = replace(assumed, version=2, valid_from_s=float(SECONDS_PER_DAY),
                        fan_can_repeat=fan_often_repeats(day_1))
    day_1 = day_1.assign(fan_can_repeat=first_day.fan_can_repeat)
    try:
        fit = calibrate(day_1)
    except ValueError as error:
        logger.warning("Rack %d is not calibrated: %s", assumed.rack_id, error)
        return [assumed, replace(first_day, reason=f"assumptions kept, day 1 failed: {error}")]
    reason = f"C (+-{fit.heat_capacitance_error:.0%}) and air flow calibrated on day 1"
    if fit.heat_capacitance_error > MAX_C_ERROR:
        fit = calibrate(day_1, HEAT_CAPACITANCE, inlet_offset=0.0)
        reason = "air flow calibrated on day 1, load too constant to find C"
    calibrated = replace(
        first_day, heat_capacitance=fit.heat_capacitance, air_mass_flow=fit.air_mass_flow,
        inlet_offset=fit.inlet_offset, reason=reason,
    )
    return [assumed, calibrate_server(day_1, calibrated)]


def trusted_readings(rack: pd.DataFrame, model: ModelVersion) -> pd.DataFrame:
    """Drop the sensors that this version does not use.

    When the power meter is wrong, silent or frozen, the heat comes from the server thermometer.
    The new column power_meter keeps only what the power meter itself has measured.
    """
    power_meter = drop_frozen(rack["it_heat_meas"])
    # A meter that shows 0 W is broken or the rack is off, the server thermometer knows which
    trusted = rack.assign(
        power_meter=power_meter.where(power_meter != 0), fan_can_repeat=model.fan_can_repeat)
    if not model.uses_power_meter:
        trusted["power_meter"] = np.nan
    if not model.uses_thermometer:
        trusted["temp_return_meas"] = np.nan
    is_silent = trusted["power_meter"].ffill(limit=MAX_READING_AGE).isna()
    trusted["it_heat_meas"] = trusted["power_meter"].mask(is_silent, heat_from_server(rack, model))
    return trusted


def filter_rack(rack: pd.DataFrame, model: ModelVersion) -> pd.DataFrame:
    """Run the Kalman filter of one rack with one version of its model."""
    return run_kalman_filter(
        trusted_readings(rack, model),
        model.heat_capacitance, model.air_mass_flow, model.inlet_offset,
    )


def last_disagreement(
    rack: pd.DataFrame, temp_estimates: pd.Series, before: float = 0.0
) -> pd.Series:
    """How far the thermometer is from the estimate, the last known value while it is silent."""
    readings = drop_frozen(rack["temp_return_meas"])
    return typical_residual(readings, temp_estimates).ffill().fillna(before)


def estimate_rack(
    rack: pd.DataFrame, versions: list[ModelVersion], disagreement_before: float = 0.0
) -> pd.DataFrame:
    """Return the state of one rack: every row is estimated with the version valid then.

    disagreement_before is the last disagreement before the first row, 0 at the very start.
    """
    state = rack[["time_s", "rack_id"]].copy()
    thermometer_offset = pd.Series(0.0, index=rack.index)
    for model in versions:
        is_valid = rack["time_s"] >= model.valid_from_s
        estimates = filter_rack(rack, model)
        state.loc[is_valid, estimates.columns] = estimates[is_valid]
        state.loc[is_valid, "model_version"] = model.version
        thermometer_offset[is_valid] = model.thermometer_offset
    # When the thermometer and the model disagree and nobody knows why, the truth can be on
    # either side, so the margin covers both. A thermometer that is wrong by a known offset still
    # shows changes: when it moves away from this offset, something else has happened
    disagreement = last_disagreement(rack, state["temp_return_est"], disagreement_before)
    state["temp_return_std"] = np.hypot(
        state["temp_return_std"], (disagreement - thermometer_offset).fillna(0))
    return state.astype({"model_version": int})


def heat_at_alarm(rack: pd.DataFrame, alarm_s: float, model: ModelVersion) -> float:
    """Return the typical heat in W in the first 30 min after an alarm."""
    heat = trusted_readings(rack, model)["it_heat_meas"].ffill()
    return float(heat[rack["time_s"] >= alarm_s].iloc[:DRIFT_WINDOW].median())


def trust_again(
    rack: pd.DataFrame, alarm_s: float, model: ModelVersion, alarm_heat: float
) -> ModelVersion | None:
    """Return a version that uses the thermometer again, None if it never fits the model.

    A short disturbance ends by itself, and without this the rack would stay without its
    thermometer and without alarms for ever. The load has to be similar to the one at the
    alarm, because at night a wrong air flow or power meter shows less.
    """
    readings = drop_frozen(rack["temp_return_meas"])
    residual = typical_residual(readings, filter_rack(rack, model)["temp_return_est"]).abs()
    heat = trusted_readings(rack, model)["it_heat_meas"].ffill()
    has_similar_load = heat.rolling(DRIFT_WINDOW).median() >= SIMILAR_LOAD * alarm_heat
    # 2 h of agreement in total, a pause during a lower load does not count
    is_checked = (rack["time_s"] >= model.valid_from_s) & has_similar_load
    agrees = (residual < RECOVERY_THRESHOLD)[is_checked]
    streak = agrees.astype(int).rolling(RECOVERY_ROWS).sum()
    checked_s = rack.loc[is_checked, "time_s"]
    span_s = checked_s - checked_s.shift(RECOVERY_ROWS - 1)
    is_recovered = (streak == RECOVERY_ROWS) & (span_s <= RECOVERY_SPAN_S)
    if not is_recovered.any():
        return None
    recovered_s = float(rack.loc[is_recovered.idxmax(), "time_s"] + STEP)
    return replace(
        model, version=model.version + 1, valid_from_s=recovered_s, uses_thermometer=True,
        thermometer_offset=0.0, knows_cause=True,
        reason=f"thermometer fits again, alarm at {alarm_s / 3600:.2f} h is over",
    )


def ask_until_sure(
    rack: pd.DataFrame, alarm_s: float, versions: list[ModelVersion], meter_scale: float
) -> list[ModelVersion]:
    """Return the new versions after an alarm, none if there is not enough data after it.

    When several causes fit, the twin asks again later with new data, because a growing fault
    leaves a clearer trace and another load shows more. When only one cause is left, there is a
    second version. When the disturbance ends first, the thermometer is used again.
    """
    trusted = trusted_readings(rack, versions[-1])
    answers, recovery = [], None
    last_s = min(alarm_s + ASKING_S, rack["time_s"].iloc[-1])
    for start_s in np.arange(alarm_s, last_s, RETRY_S):
        window = collect_window(trusted, start_s)
        if window is None or (recovery and recovery.valid_from_s <= window["time_s"].iloc[-1]):
            break
        answer = explain_alarm(trusted, window, alarm_s, versions, meter_scale)
        if answer.knows_cause:
            answers.append(replace(answer, version=answer.version + len(answers)))
            recovery = None
            break
        if not answers:
            answers = [answer]
            recovery = trust_again(rack, alarm_s, answer, heat_at_alarm(rack, alarm_s, answer))
    if answers and not answers[-1].uses_thermometer:
        alarm_heat = heat_at_alarm(rack, alarm_s, answers[-1])
        recovery = recovery or trust_again(rack, alarm_s, answers[-1], alarm_heat)
    return [*answers, recovery] if recovery else answers


def is_asking_over(rack: pd.DataFrame, alarm_s: float, versions: list[ModelVersion]) -> bool:
    """Tell if new data cannot change the answer to an alarm that has dropped the thermometer."""
    if versions[-1].uses_thermometer:
        return False
    if versions[-1].knows_cause:
        return True
    before_alarm = [version for version in versions if version.uses_thermometer][-1]
    last_question_s = alarm_s + ASKING_S - RETRY_S
    return (rack["time_s"].iloc[-1] >= alarm_s + ASKING_S
            and collect_window(trusted_readings(rack, before_alarm), last_question_s) is not None)


def react_to_alarms(
    rack: pd.DataFrame, versions: list[ModelVersion], meter_scale: float, checked_s: float = 0.0
) -> tuple[list[ModelVersion], float | None]:
    """Look for drift alarms after checked_s and add the new versions.

    Returns:
        All versions and the time of an alarm that still waits for data, None if there is none.
    """
    versions = list(versions)
    alarm_s = None
    while versions[-1].uses_thermometer:
        model = versions[-1]
        is_checked = rack["time_s"] >= model.valid_from_s
        temp_estimates = filter_rack(rack, model)["temp_return_est"]
        alarm_s = detect_drift(rack[is_checked], temp_estimates[is_checked], checked_s)
        if alarm_s is None:
            break
        answers = ask_until_sure(rack, alarm_s, versions, meter_scale)
        if not answers:
            break
        versions += answers
    return versions, alarm_s


def find_versions(rack: pd.DataFrame) -> list[ModelVersion]:
    """Calibrate one rack on day 1 and react to every drift alarm from day 2 on."""
    day_1 = rack[rack["time_s"] < SECONDS_PER_DAY]
    versions = calibrate_first_day(day_1)
    if len(versions) == 1:
        return versions  # day 1 is not over yet
    # Only changes count, so constant errors of the flow meter and the inlet sensor do not
    # matter: both reference values start from what was calibrated on day 1
    meter_scale = versions[-1].air_mass_flow / metered_flow(day_1)
    rack = rack.assign(temp_inlet_calc=rack["temp_inlet_calc"] + versions[-1].inlet_offset)
    return react_to_alarms(rack, versions, meter_scale)[0]


def run_versions(measurements: pd.DataFrame, versions: list[ModelVersion]) -> pd.DataFrame:
    """Rebuild the digital state of all racks from the measurements and the version log."""
    states = [
        estimate_rack(rack, [version for version in versions if version.rack_id == rack_id])
        for rack_id, rack in measurements.groupby("rack_id")
    ]
    return pd.concat(states).sort_index()


def run_digital_state(measurements: pd.DataFrame) -> tuple[pd.DataFrame, list[ModelVersion]]:
    """Estimate the temperature of every rack, one filter per rack.

    Racks influence each other only through the inlet air, and every rack measures its own.
    """
    try:
        coupling = calibrate_coupling(measurements[measurements["time_s"] < SECONDS_PER_DAY])
        temp_inlet_calc = calculate_inlet(measurements, coupling)
    except ValueError as error:
        logger.warning("The inlet sensors have no witness: %s", error)
        temp_inlet_calc = np.nan
    table = measurements.assign(temp_inlet_calc=temp_inlet_calc)
    versions = []
    for _, rack in table.groupby("rack_id"):
        versions += find_versions(rack)
    return run_versions(measurements, versions), versions


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    truth = simulate_racks(coupling_matrix(3), clogged_rack=2)
    measurements = add_sensor_faults(truth)
    state, versions = run_digital_state(measurements)

    version_table = pd.DataFrame([asdict(version) for version in versions])
    # Own folder with the truth and the measurements of the same run, so the files fit together
    output_dir = OUTPUT_DIR / "digital_state"
    output_dir.mkdir(parents=True, exist_ok=True)
    truth.to_csv(output_dir / "truth.csv", index=False)
    measurements.to_csv(output_dir / "measurements.csv", index=False)
    version_table.to_csv(output_dir / "model_versions.csv", index=False)
    state.to_csv(output_dir / "digital_state.csv", index=False)
    logger.info("%s", version_table.round(3).to_string(index=False))

    log_error("Thermometers", measurements["temp_return_meas"] - truth["temp_return"])
    log_error("Digital state", state["temp_return_est"] - truth["temp_return"])
