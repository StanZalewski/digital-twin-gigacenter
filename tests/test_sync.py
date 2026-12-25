import pandas as pd
import pytest

from data.sync import synchronize
from data.telemetry import SENSOR_TIMING
from estimation.calibrate import calibrate


@pytest.fixture(scope="module")
def synced(telemetry):
    return synchronize(telemetry)


def test_synced_table_has_the_contract_columns_on_a_10_s_grid(measurements, synced):
    assert set(synced.columns) == set(measurements.columns)
    assert (synced["time_s"].diff().dropna() == 10).all()


@pytest.mark.parametrize("sensor", SENSOR_TIMING)
def test_every_reading_is_used_exactly_once(sensor, telemetry, synced):
    sent = telemetry.loc[telemetry["sensor"] == sensor, "value"]

    assert sorted(synced[sensor].dropna()) == sorted(sent)


def test_row_has_a_reading_from_the_last_10_seconds(measurements, synced):
    # Jitter is 0-3 s, so the reading taken at time t belongs to the row t + 10 s
    rows = synced.merge(measurements, on="time_s", suffixes=("", "_original"))
    previous = rows["temp_return_meas_original"].shift()

    pd.testing.assert_series_equal(
        rows["temp_return_meas"][1:], previous[1:], check_names=False
    )


def test_dead_sensor_becomes_nan(telemetry):
    dead_from_s = 3600
    is_dead = (telemetry["sensor"] == "fan_speed_meas") & (telemetry["arrival_s"] > dead_from_s)

    synced = synchronize(telemetry[~is_dead])

    assert synced.loc[synced["time_s"] > dead_from_s, "fan_speed_meas"].isna().all()


def test_two_racks_are_not_mixed(telemetry):
    second_rack = telemetry.assign(rack_id=2, value=telemetry["value"] + 1000)
    both = pd.concat([telemetry, second_rack]).sort_values("arrival_s")

    synced = synchronize(both)

    for rack_id, source in ((1, telemetry), (2, second_rack)):
        rack = synced[synced["rack_id"] == rack_id].reset_index(drop=True)
        pd.testing.assert_frame_equal(rack, synchronize(source))


def test_delay_correction_improves_the_calibration(measurements, telemetry, synced):
    ideal_c = calibrate(measurements).heat_capacitance

    synced_error = abs(calibrate(synced).heat_capacitance - ideal_c)
    raw = synchronize(telemetry, correct_delay=False)
    raw_error = abs(calibrate(raw).heat_capacitance - ideal_c)

    assert synced_error < 0.3 * raw_error


def test_message_written_twice_changes_nothing(telemetry):
    twice = pd.concat([telemetry, telemetry[::7]], ignore_index=True)

    pd.testing.assert_frame_equal(synchronize(twice), synchronize(telemetry))
