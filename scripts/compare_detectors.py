"""Compare four ways to raise a drift alarm on the same random racks (docs/false_alarms.md)."""
import argparse
import logging
import math
from multiprocessing import Pool

import numpy as np
import pandas as pd

from data.faults import freeze, shift
from data.generate import (
    OUTPUT_DIR,
    RACK_POWER_DAY,
    RACK_POWER_NIGHT,
    TEMP_NOISE_STD,
    add_sensor_faults,
    simulate_truth,
)
from data.mismatch import (
    ALL_EFFECTS,
    SECOND_MASS,
    TWICE_AS_LARGE,
    Mismatch,
    rerun_real_rack,
)
from estimation.calibrate import SECONDS_PER_DAY
from estimation.digital_state import calibrate_first_day, trusted_readings
from estimation.inputs import ModelInputs, prepare_inputs
from estimation.kalman import OUTLIER_SIGMAS, START_TEMP, START_VAR
from model.steady_state import C_A
from scripts.one_rack_check import STEP

logger = logging.getLogger(__name__)

N_DAYS = 4          # day 1 calibration, a fault starts on day 3 and has at least 32 h to show
FIRST_SEED = 4000   # the settings below were chosen on the seeds 3000 to 3099
Z_95 = 1.96         # -, normal distribution, 95 %
MOVED_LOAD = "all three, other load every day"
RACKS = {
    "same model": Mismatch(),
    "second thermal mass": SECOND_MASS,
    "all three": ALL_EFFECTS,
    MOVED_LOAD: ALL_EFFECTS,
    "all three, twice as large": TWICE_AS_LARGE,
}
HEALTHY = "healthy"
SENSOR_FAULTS = {  # name: (sensor, constant error)
    "thermometer +1 degC": ("temp_return_meas", 1.0),
    "thermometer +0.5 degC": ("temp_return_meas", 0.5),
    "power meter +1.5 kW": ("it_heat_meas", 1500.0),
    "power meter +0.75 kW": ("it_heat_meas", 750.0),
    "inlet sensor +0.5 degC": ("temp_inlet_meas", 0.5),
}
FROZEN = "thermometer frozen"
FLOW_LOSS = {"air flow -10 %": (0.10, 0.0), "air flow -5 %": (0.05, 0.0),
             "air flow -10 % in 12 h": (0.10, 12.0)}  # name: (share, hours until it is complete)
FAULTS = [*FLOW_LOSS, *SENSOR_FAULTS, FROZEN]

CUSUM_SLACK = 0.5      # -, standard deviations that are always forgiven
CUSUM_LIMIT = 60.0     # -, alarm level of the sum
BIAS_START_STD = 300.0  # W, how large the unknown heat can be at the start
BIAS_STEP_STD = 10.0   # W, how much it can change in one step
BIAS_LIMIT = 600.0     # W, alarm level


def moved_load(time_s: np.ndarray, seed: int) -> np.ndarray:
    """Daily load whose start and end move by up to 2 h, another way every day."""
    rng = np.random.default_rng([seed, 9])
    hours = time_s / 3600
    heat = np.full(len(hours), float(RACK_POWER_NIGHT))
    for day in range(math.ceil(hours[-1] / 24)):
        start_h, end_h = 24 * day + rng.uniform(6, 10), 24 * day + rng.uniform(18, 22)
        heat[(hours >= start_h) & (hours < end_h)] = RACK_POWER_DAY
    return heat


def make_measurements(rack: str, fault: str, seed: int) -> tuple[pd.DataFrame, float]:
    """Return the measurements of one random rack and the hour in which the fault starts."""
    rng = np.random.default_rng([seed, 3])
    heat_capacitance, air_flow = rng.uniform(150_000, 300_000), rng.uniform(1.3, 1.6)
    start_h = rng.uniform(48 + 6, 48 + 16)
    truth = simulate_truth(heat_capacitance, air_flow, N_DAYS)
    hours = truth["time_s"].to_numpy() / 3600
    if rack == MOVED_LOAD:
        truth["it_heat"] = moved_load(truth["time_s"].to_numpy(), seed)
    if fault in FLOW_LOSS:
        share, duration_h = FLOW_LOSS[fault]
        progress = np.clip((hours - start_h) / duration_h, 0, 1) if duration_h else hours >= start_h
        truth["air_mass_flow"] *= 1 - share * progress
    truth = rerun_real_rack(truth, RACKS[rack], heat_capacitance)
    measurements = add_sensor_faults(truth.assign(temp_return=truth["temp_sensor"]), seed)
    if fault in SENSOR_FAULTS:
        measurements = shift(measurements, *SENSOR_FAULTS[fault], start_h)
    elif fault == FROZEN:
        measurements = freeze(measurements, "temp_return_meas", start_h)
    return measurements, start_h


def filter_with_bias(
    inputs: ModelInputs, readings: np.ndarray, heat_capacitance: float,
    start_std: float, step_std: float,
) -> pd.DataFrame:
    """Kalman filter with an unknown heat as a second state (Friedland 1969).

    With start_std = step_std = 0 the unknown heat stays 0 and this is the filter of the twin.

    Returns:
        temp: estimated temperature, innovation: difference between the reading and the
        prediction in standard deviations, NaN without a reading, bias: unknown heat in W.
    """
    temp, bias = START_TEMP, 0.0
    temp_var, both_var, bias_var = START_VAR, 0.0, start_std**2
    gain_dt = STEP / heat_capacitance
    rows = zip(inputs.it_heat, inputs.air_mass_flow, inputs.temp_inlet,
               inputs.heat_var, inputs.flow_var, inputs.inlet_var)
    result = np.empty((len(readings), 3))
    for k, (heat, flow, inlet, heat_var, flow_var, inlet_var) in enumerate(rows):
        innovation = math.nan
        if not math.isnan(readings[k]):
            variance = temp_var + TEMP_NOISE_STD**2
            deviation = math.sqrt(variance)
            limit = OUTLIER_SIGMAS * deviation
            difference = min(max(readings[k] - temp, -limit), limit)
            innovation = difference / deviation
            temp_gain, bias_gain = temp_var / variance, both_var / variance
            temp, bias = temp + temp_gain * difference, bias + bias_gain * difference
            bias_var -= bias_gain * both_var
            both_var *= 1 - temp_gain
            temp_var *= 1 - temp_gain
        result[k] = temp, innovation, bias
        balance_var = heat_var + (C_A * (temp - inlet)) ** 2 * flow_var
        balance_var += (C_A * flow) ** 2 * inlet_var
        decay = 1 - gain_dt * flow * C_A
        temp += gain_dt * (heat + bias - flow * C_A * (temp - inlet))
        temp_var = (decay**2 * temp_var + 2 * decay * gain_dt * both_var
                    + gain_dt**2 * (bias_var + balance_var))
        both_var = decay * both_var + gain_dt * bias_var
        bias_var += step_std**2
    return pd.DataFrame(result, columns=["temp", "innovation", "bias"])


def cusum(innovation: np.ndarray, slack: float) -> np.ndarray:
    """Return the larger of the two sums of Page (1954), for readings too high and too low."""
    high = low = 0.0
    sums = np.empty(len(innovation))
    for k, value in enumerate(innovation):
        if not math.isnan(value):
            high = max(0.0, high + value - slack)
            low = max(0.0, low - value - slack)
        sums[k] = max(high, low)
    return sums


def median_is_far(residual: pd.Series, minutes: int, threshold: float) -> np.ndarray:
    """Return True where the median of the last minutes is further from 0 than the threshold."""
    window = minutes * 60 // STEP
    median = residual.rolling(window, min_periods=window // 2).median()
    return (median.abs() > threshold).to_numpy()


def find_alarms(measurements: pd.DataFrame) -> dict[str, float]:
    """Return the hour of the first alarm of every detector, NaN without an alarm.

    Every detector starts to watch after day 1, when the rack is calibrated.
    """
    is_day_1 = (measurements["time_s"] < SECONDS_PER_DAY).to_numpy()
    model = calibrate_first_day(measurements[is_day_1])[-1]
    inputs = prepare_inputs(
        trusted_readings(measurements, model), model.air_mass_flow, model.inlet_offset)
    readings = measurements["temp_return_meas"].to_numpy()
    plain = filter_with_bias(inputs, readings, model.heat_capacitance, 0.0, 0.0)
    with_bias = filter_with_bias(
        inputs, readings, model.heat_capacitance, BIAS_START_STD, BIAS_STEP_STD)
    residual = (readings - plain["temp"]).mask(is_day_1)
    alarms = {
        "median 30 min > 0.3 degC (old)": median_is_far(residual, 30, 0.3),
        "median 90 min > 0.25 degC (new)": median_is_far(residual, 90, 0.25),
        "CUSUM": cusum(plain["innovation"].mask(is_day_1).to_numpy(), CUSUM_SLACK) > CUSUM_LIMIT,
        "bias as a state": (with_bias["bias"].abs().to_numpy() > BIAS_LIMIT) & ~is_day_1,
    }
    hours = measurements["time_s"].to_numpy() / 3600
    return {name: float(hours[alarm.argmax()]) if alarm.any() else math.nan
            for name, alarm in alarms.items()}


def run_job(job: tuple[str, str, int]) -> list[dict]:
    """Return one row per detector for one rack and one fault."""
    rack, fault, seed = job
    measurements, start_h = make_measurements(rack, fault, seed)
    return [{"rack": rack, "fault": fault, "seed": seed, "detector": name,
             "delay_h": alarm_h - start_h, "alarm_h": alarm_h}
            for name, alarm_h in find_alarms(measurements).items()]


def wilson_interval(count: int, total: int) -> tuple[float, float]:
    """Return the 95 % confidence interval of a share (Wilson 1927)."""
    share = count / total
    center = share + Z_95**2 / (2 * total)
    spread = Z_95 * math.sqrt(share * (1 - share) / total + Z_95**2 / (4 * total**2))
    scale = 1 + Z_95**2 / total
    return max(0.0, (center - spread) / scale), min(1.0, (center + spread) / scale)


def count_alarms(results: pd.DataFrame) -> pd.DataFrame:
    """Count false alarms of healthy racks and missed faults, with 95 % confidence intervals.

    A rack with an alarm before the fault says nothing about the detection of this fault.
    """
    rows = []
    for (rack, fault, detector), group in results.groupby(
            ["rack", "fault", "detector"], sort=False):
        is_healthy = fault == HEALTHY
        fair = group if is_healthy else group[~(group["delay_h"] < 0)]
        is_bad = fair["alarm_h"].notna() if is_healthy else fair["alarm_h"].isna()
        low, high = wilson_interval(int(is_bad.sum()), len(fair)) if len(fair) else (0.0, 1.0)
        rows.append({
            "rack": rack, "fault": fault, "detector": detector, "racks": len(fair),
            "false_alarms" if is_healthy else "missed": int(is_bad.sum()),
            "low": low, "high": high,
            "delay_h": math.nan if is_healthy else fair["delay_h"].median(),
            "delay_90_h": math.nan if is_healthy else fair["delay_h"].quantile(0.9),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=200, help="number of random racks")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("need at least 1 rack")
    seeds = range(FIRST_SEED, FIRST_SEED + args.seeds)
    jobs = [(rack, fault, seed) for rack in RACKS for fault in [HEALTHY, *FAULTS] for seed in seeds]
    logger.info("%d runs", len(jobs))
    with Pool() as pool:
        rows = [row for part in pool.imap(run_job, jobs, chunksize=8) for row in part]
    table = count_alarms(pd.DataFrame(rows))
    output_dir = OUTPUT_DIR / "detectors"
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_dir / "alarms.csv", index=False)
    table.round(4).to_csv(output_dir / "summary.csv", index=False)
    logger.info("%s", table.round(2).to_string(index=False))
