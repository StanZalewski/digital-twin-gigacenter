import pytest

from data.sync import synchronize
from data.telemetry import SENSOR_TIMING
from estimation.delays import find_thermometer_delay

CONTRACT_DELAY_S = (
    SENSOR_TIMING["temp_return_meas"].delay_s - SENSOR_TIMING["it_heat_meas"].delay_s
)


def later(telemetry, sensor, extra_s):
    is_sensor = telemetry["sensor"] == sensor
    return telemetry.assign(arrival_s=telemetry["arrival_s"] + extra_s * is_sensor)


@pytest.mark.parametrize("extra_s", [-10, 0, 40])
def test_delay_is_found_within_its_own_error(extra_s, telemetry):
    found = find_thermometer_delay(later(telemetry, "temp_return_meas", extra_s))

    assert found.delay_error_s < 6
    assert abs(found.delay_s - CONTRACT_DELAY_S - extra_s) < 2 * found.delay_error_s


def test_steady_load_shows_no_delay(telemetry):
    night = telemetry[telemetry["arrival_s"] < 7 * 3600]

    assert find_thermometer_delay(night).delay_error_s > 60


def test_two_racks_are_rejected(telemetry):
    telemetry = telemetry.assign(rack_id=telemetry.index % 2)

    with pytest.raises(ValueError, match="one rack"):
        find_thermometer_delay(telemetry)


def test_silent_power_meter_is_rejected(telemetry):
    with pytest.raises(ValueError, match="it_heat_meas"):
        find_thermometer_delay(telemetry[telemetry["sensor"] != "it_heat_meas"])


def test_found_delay_replaces_the_one_of_the_contract(telemetry):
    late = later(telemetry, "temp_return_meas", 40)
    found = {"temp_return_meas": SENSOR_TIMING["temp_return_meas"].delay_s + 40}

    synced = synchronize(late, found_delays=found)

    expected = synchronize(telemetry)["temp_return_meas"]
    assert synced["temp_return_meas"][: len(expected)].equals(expected)
