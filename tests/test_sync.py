import pytest

from data.generate import add_sensor_faults, simulate_truth
from data.sync import synchronize
from data.telemetry import SENSOR_TIMING, make_raw_telemetry
from estimation.calibrate import calibrate


@pytest.fixture(scope="module")
def measurements():
    return add_sensor_faults(simulate_truth())


@pytest.fixture(scope="module")
def telemetry(measurements):
    return make_raw_telemetry(measurements)


def test_synced_table_has_the_contract_columns_on_a_10_s_grid(measurements, telemetry):
    synced = synchronize(telemetry)

    assert set(synced.columns) == set(measurements.columns)
    assert (synced["time_s"].diff().dropna() == 10).all()


def test_every_temperature_reading_is_used_at_most_once(measurements, telemetry):
    synced = synchronize(telemetry)

    readings = synced["temp_return_meas"].dropna()
    assert readings.is_unique
    assert len(readings) == measurements["temp_return_meas"].notna().sum()


def test_dead_sensor_becomes_nan_instead_of_an_old_value(telemetry):
    dead_from_s = 3600
    is_dead = (telemetry["sensor"] == "fan_speed_meas") & (telemetry["arrival_s"] > dead_from_s)

    synced = synchronize(telemetry[~is_dead])

    hold_s = 3 * SENSOR_TIMING["fan_speed_meas"].period_s
    is_late = synced["time_s"] > dead_from_s + hold_s
    assert synced.loc[is_late, "fan_speed_meas"].isna().all()


def test_delay_correction_improves_the_calibration(measurements, telemetry):
    ideal_c = calibrate(measurements)

    synced_error = abs(calibrate(synchronize(telemetry)) - ideal_c)
    raw_error = abs(calibrate(synchronize(telemetry, correct_delay=False)) - ideal_c)

    assert synced_error < 0.3 * raw_error
