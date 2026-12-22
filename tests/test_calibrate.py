import pytest

from data.generate import add_sensor_faults, simulate_truth
from estimation.calibrate import calibrate
from scripts.one_rack_check import HEAT_CAPACITANCE


def test_calibrate_finds_true_heat_capacitance():
    measurements = add_sensor_faults(simulate_truth())

    assert calibrate(measurements) == pytest.approx(HEAT_CAPACITANCE, rel=0.15)