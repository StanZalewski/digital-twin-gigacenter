import pytest

from data.drift import DRIFT_START_S, DRIFTED_FLOW, add_flow_drift
from data.generate import add_sensor_faults, simulate_truth
from estimation.digital_state import run_digital_state


def test_healthy_rack_has_only_the_day_1_calibration():
    _, versions = run_digital_state(add_sensor_faults(simulate_truth()))

    assert [version.version for version in versions] == [1, 2]


def test_drift_creates_a_new_model_version():
    truth = add_flow_drift(simulate_truth())

    estimates, versions = run_digital_state(add_sensor_faults(truth))

    assert len(versions) == 3
    assert versions[-1].valid_from_s > DRIFT_START_S
    assert versions[-1].air_mass_flow == pytest.approx(DRIFTED_FLOW, rel=0.02)
    is_recalibrated = truth["time_s"] >= versions[-1].valid_from_s
    assert (estimates - truth["temp_return"])[is_recalibrated].abs().max() < 0.5
