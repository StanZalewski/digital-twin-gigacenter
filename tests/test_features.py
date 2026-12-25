import numpy as np
import pytest

from data.faults import shift, silence
from data.generate import add_sensor_faults
from estimation.digital_state import run_digital_state
from estimation.features import build_features, load_features


@pytest.fixture(scope="module")
def features(racks_measurements):
    return build_features(racks_measurements, *run_digital_state(racks_measurements))


def test_one_row_per_time_step_and_rack(features, racks_measurements):
    keys = ["time_s", "rack_id"]

    assert (features[keys] == racks_measurements[keys]).all().all()


@pytest.mark.parametrize(
    ("column", "tolerance"),
    [("it_heat", 0.05), ("air_mass_flow", 0.05), ("temp_inlet", 0.02), ("cooling_power", 0.05),
     ("temp_outside", 0.001), ("temp_return_est", 0.01)],
)
def test_features_are_close_to_the_truth(column, tolerance, features, racks_truth):
    truth_column = "temp_return" if column == "temp_return_est" else column
    is_day_2 = features["time_s"] >= 24 * 3600

    error = (features[column] / racks_truth[truth_column] - 1)[is_day_2]

    assert np.sqrt((error**2).mean()) < tolerance


def test_heat_comes_from_the_sensor_that_the_twin_trusts(truth, measurements):
    broken = shift(measurements, "it_heat_meas", 3000.0, start_h=36)

    features = build_features(broken, *run_digital_state(broken))

    is_known = features["time_s"] >= 38 * 3600
    assert (features["it_heat"] - truth["it_heat"])[is_known].mean() == pytest.approx(0, abs=300)


def test_silent_cooling_meter_gives_nan_and_not_an_old_value(measurements):
    broken = silence(measurements, "cooling_power_meas", 30, 31)

    cooling_power = build_features(broken, *run_digital_state(broken))["cooling_power"]

    assert cooling_power[30 * 360 + 60 : 31 * 360].isna().all()
    assert cooling_power[31 * 360 + 1 :].notna().all()


def test_residual_shows_a_thermometer_that_is_not_used(truth):
    broken = shift(add_sensor_faults(truth), "temp_return_meas", 1.0, start_h=36)

    features = build_features(broken, *run_digital_state(broken))

    assert features["residual"].iloc[-1] == pytest.approx(1.0, abs=0.2)


def test_saved_features_can_be_read_by_rack_and_time(tmp_path, features):
    path = tmp_path / "features.csv"
    features.to_csv(path, index=False)

    loaded = load_features(path, rack_id=2, start_s=3600, end_s=7200)

    assert set(loaded["rack_id"]) == {2}
    assert loaded["time_s"].min() == 3600
    assert len(loaded) == 360
    assert len(load_features(path)) == len(features)
