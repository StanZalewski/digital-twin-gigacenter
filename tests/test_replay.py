import numpy as np
import pandas as pd
import pytest

from data.replay import LONGEST_DELAY_S, read_telemetry, replay
from data.sync import synchronize
from estimation.digital_state import run_digital_state
from estimation.live import LiveTwin

HOUR_S = 3600


def test_file_gives_the_same_telemetry(tmp_path, telemetry):
    path = tmp_path / "telemetry.csv"
    telemetry[::-1].to_csv(path, index=False)

    pd.testing.assert_frame_equal(read_telemetry(path), telemetry, check_dtype=False)


def test_unknown_sensors_and_empty_values_are_skipped(tmp_path, telemetry):
    extra = telemetry[:2].assign(sensor=["humidity", "it_heat_meas"], value=[40.0, np.nan])
    path = tmp_path / "telemetry.csv"
    pd.concat([telemetry, extra]).to_csv(path, index=False)

    assert len(read_telemetry(path)) == len(telemetry)


def test_file_without_a_contract_column_is_rejected(tmp_path, telemetry):
    path = tmp_path / "telemetry.csv"
    telemetry.drop(columns="rack_id").to_csv(path, index=False)

    with pytest.raises(ValueError, match="no column rack_id"):
        read_telemetry(path)


def test_file_without_known_sensors_is_rejected(tmp_path, telemetry):
    path = tmp_path / "telemetry.csv"
    telemetry.assign(sensor="humidity").to_csv(path, index=False)

    with pytest.raises(ValueError, match="no messages"):
        read_telemetry(path)


def test_values_that_are_no_numbers_are_skipped(tmp_path, telemetry):
    path = tmp_path / "telemetry.csv"
    values = telemetry["value"].astype(object)
    values[[100, 200, 300]] = ["ERR", np.inf, "-"]
    telemetry.assign(value=values).to_csv(path, index=False)

    read = read_telemetry(path)

    assert len(read) == len(telemetry) - 3
    assert np.isfinite(read["value"]).all()


def test_rack_without_a_power_meter_is_rejected(tmp_path, telemetry):
    path = tmp_path / "telemetry.csv"
    second = telemetry[telemetry["sensor"] != "it_heat_meas"].assign(rack_id=7)
    pd.concat([telemetry, second]).to_csv(path, index=False)

    with pytest.raises(ValueError, match=r"no power meter .* rack \[7\]"):
        read_telemetry(path)


def test_time_has_to_start_with_the_run(tmp_path, telemetry):
    path = tmp_path / "telemetry.csv"
    telemetry.assign(arrival_s=telemetry["arrival_s"] + 100_000).to_csv(path, index=False)

    with pytest.raises(ValueError, match="from the start of the run"):
        read_telemetry(path)


def test_new_rows_together_are_the_whole_table(telemetry):
    first_hours = telemetry[telemetry["arrival_s"] < 6 * HOUR_S]
    full = synchronize(first_hours)

    parts = []
    for now_s, new_rows in replay(first_hours, every_s=1234):
        assert new_rows["time_s"].iloc[-1] <= now_s - LONGEST_DELAY_S
        parts.append(new_rows)

    table = pd.concat(parts, ignore_index=True)
    pd.testing.assert_frame_equal(table, full[: len(table)])


def test_dead_rack_keeps_its_rows(telemetry):
    second_rack = telemetry[telemetry["arrival_s"] < HOUR_S].assign(rack_id=2)
    both = pd.concat([telemetry[telemetry["arrival_s"] < 3 * HOUR_S], second_rack])

    *_, (_, last_rows) = replay(both.sort_values("arrival_s", ignore_index=True), HOUR_S / 2)

    assert (last_rows["rack_id"] == 2).mean() == 0.5
    assert last_rows.loc[last_rows["rack_id"] == 2, "it_heat_meas"].isna().all()


def test_rack_that_starts_later_is_skipped_with_a_warning(telemetry, caplog):
    first = telemetry[telemetry["arrival_s"] < 5 * HOUR_S]
    late = first[first["arrival_s"] > 3 * HOUR_S].assign(rack_id=2)
    both = pd.concat([first, late]).sort_values("arrival_s", ignore_index=True)

    tables = [rows for _, rows in replay(both, HOUR_S)]

    assert set(pd.concat(tables)["rack_id"]) == {1}
    assert "Rack [2] starts after the first update" in caplog.text


@pytest.mark.parametrize("sensor, scale, offset", [
    ("it_heat_meas", 1e-3, 0), ("temp_return_meas", 1.8, 32), ("temp_supply_meas", 1, 273.15),
    ("air_mass_flow_meas", 3000, 0), ("fan_speed_meas", 100, 0),
])
def test_wrong_unit_gives_a_warning(tmp_path, telemetry, caplog, sensor, scale, offset):
    path = tmp_path / "telemetry.csv"
    is_wrong = telemetry["sensor"] == sensor
    value = telemetry["value"].where(~is_wrong, telemetry["value"] * scale + offset)
    telemetry.assign(value=value).to_csv(path, index=False)

    read_telemetry(path)

    assert [record.args[1] for record in caplog.records] == [sensor]


def test_right_units_give_no_warning(tmp_path, telemetry, caplog):
    telemetry.to_csv(tmp_path / "telemetry.csv", index=False)

    read_telemetry(tmp_path / "telemetry.csv")

    assert not caplog.records


def test_live_state_is_the_same_as_the_one_calculated_at_the_end(telemetry):
    twin = LiveTwin()
    tables, states = zip(*[(rows, twin.update(rows)) for _, rows in replay(telemetry, 7 * HOUR_S)])

    state, versions = run_digital_state(pd.concat(tables, ignore_index=True))

    pd.testing.assert_frame_equal(pd.concat(states, ignore_index=True), state, rtol=1e-9)
    assert str(twin.versions) == str(versions)
