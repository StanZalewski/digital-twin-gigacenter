import pytest

from data.controlled import add_pi_control
from data.generate import add_sensor_faults, simulate_truth
from data.racks import coupling_matrix, simulate_racks
from data.telemetry import make_raw_telemetry


@pytest.fixture(scope="session")
def truth():
    return simulate_truth()


@pytest.fixture(scope="session")
def measurements(truth):
    return add_sensor_faults(truth)


@pytest.fixture(scope="session")
def telemetry(measurements):
    return make_raw_telemetry(measurements)


@pytest.fixture(scope="session")
def controlled_truth(truth):
    return add_pi_control(truth)


@pytest.fixture(scope="session")
def racks_truth():
    return simulate_racks(coupling_matrix(3))


@pytest.fixture(scope="session")
def racks_measurements(racks_truth):
    return add_sensor_faults(racks_truth)
