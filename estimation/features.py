"""Feature store: one table with everything that the KPIs, the anomaly score and ML need."""
from pathlib import Path

import pandas as pd

from estimation.digital_state import trusted_readings
from estimation.drift import typical_residual
from estimation.inputs import drop_frozen, prepare_inputs
from estimation.model_version import ModelVersion

# Steps after which a silent sensor has no value any more: 3 periods, see docs/data_contract.md
MAX_AGE = {"temp_outside_meas": 90, "cooling_power_meas": 18}


def rack_features(
    rack: pd.DataFrame, state: pd.DataFrame, versions: list[ModelVersion]
) -> pd.DataFrame:
    """Return the features of one rack, its state and measurements have the same rows."""
    features = state.copy()
    for model in versions:
        is_valid = rack["time_s"] >= model.valid_from_s
        inputs = prepare_inputs(
            trusted_readings(rack, model), model.air_mass_flow, model.inlet_offset
        )
        used = pd.DataFrame({
            "it_heat": inputs.it_heat,
            "air_mass_flow": inputs.air_mass_flow,
            "temp_inlet": inputs.temp_inlet,
        }, index=rack.index)
        features.loc[is_valid, used.columns] = used[is_valid]
    features["temp_rise"] = features["temp_return_est"] - features["temp_inlet"]
    readings = drop_frozen(rack["temp_return_meas"])
    features["residual"] = typical_residual(readings, features["temp_return_est"])
    for sensor, max_age in MAX_AGE.items():
        features[sensor.removesuffix("_meas")] = rack[sensor].ffill(limit=max_age)
    return features


def build_features(
    measurements: pd.DataFrame, state: pd.DataFrame, versions: list[ModelVersion]
) -> pd.DataFrame:
    """Return the features of all racks, one row per time step and rack."""
    tables = [
        rack_features(
            rack, state.loc[rack.index],
            [version for version in versions if version.rack_id == rack_id],
        )
        for rack_id, rack in measurements.groupby("rack_id")
    ]
    return pd.concat(tables).sort_index()


def load_features(
    path: Path, rack_id: int | None = None, start_s: float = 0, end_s: float = float("inf")
) -> pd.DataFrame:
    """Read the features of one rack (None = all) with start_s <= time_s < end_s."""
    features = pd.read_csv(path)
    is_wanted = features["time_s"].between(start_s, end_s, inclusive="left")
    if rack_id is not None:
        is_wanted &= features["rack_id"] == rack_id
    return features[is_wanted].reset_index(drop=True)
