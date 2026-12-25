import numpy as np
import pandas as pd
import pytest

from data.drift import add_slow_clogging
from data.faults import freeze, glitch, shift, silence
from data.generate import add_sensor_faults, simulate_truth
from data.racks import coupling_matrix, simulate_racks
from estimation.digital_state import RECOVERY_SPAN_S, run_digital_state
from estimation.live import KEPT_S, LiveTwin

THERMOMETER = "temp_return_meas"


def run_live(measurements: pd.DataFrame, every_h: float) -> tuple[pd.DataFrame, LiveTwin]:
    twin = LiveTwin()
    parts = measurements.groupby(measurements["time_s"] // (every_h * 3600))
    states = [twin.update(rows.reset_index(drop=True)) for _, rows in parts]
    return pd.concat(states, ignore_index=True), twin


def assert_same(measurements: pd.DataFrame, every_h: float) -> LiveTwin:
    state, versions = run_digital_state(measurements)
    live_state, twin = run_live(measurements, every_h)

    pd.testing.assert_frame_equal(live_state, state, rtol=1e-9)
    # Compared as text, because a rack without a server thermometer has NaN there
    assert [str(version) for version in twin.versions] == [str(version) for version in versions]
    return twin


BROKEN = {
    "wrong thermometer": lambda m: shift(m, THERMOMETER, 1.0, 30),
    "unclear cause": lambda m: shift(m, THERMOMETER, 1.0, 30).assign(temp_server_meas=np.nan),
    "short glitch": lambda m: glitch(m, THERMOMETER, 1.0, 30, 31.5),
    "silent for longer than the kept rows": lambda m: silence(m, THERMOMETER, 28, 44),
    "frozen fan sensor": lambda m: freeze(m, "fan_speed_meas", 30),
    "slow and wrong thermometer": lambda m: shift(m, THERMOMETER, 1.0, 30).assign(
        temp_return_meas=lambda t: t[THERMOMETER].where(t["time_s"] % 90 == 0)),
    "dead inlet sensor": lambda m: silence(m, "temp_inlet_meas", 30, 99),
}


@pytest.mark.parametrize("name", BROKEN)
def test_live_state_is_the_same_after_a_fault(name, measurements):
    assert_same(BROKEN[name](measurements), every_h=5)


@pytest.mark.parametrize("every_h", [0.5, 24, 48])
def test_result_does_not_depend_on_the_time_between_updates(every_h, measurements):
    assert_same(measurements, every_h)


@pytest.fixture(scope="module")
def six_days():
    return add_sensor_faults(simulate_truth(n_days=6))


LONG = {
    "wrong thermometer that recovers after 3 days": lambda m: glitch(m, THERMOMETER, 1.0, 30, 100),
    "unclear cause that recovers after 4 days": lambda m: glitch(
        m, THERMOMETER, 1.0, 30, 125).assign(temp_server_meas=np.nan),
    "unclear cause for ever": lambda m: shift(
        m, THERMOMETER, 1.0, 30).assign(temp_server_meas=np.nan),
}


@pytest.mark.parametrize("name", LONG)
def test_old_alarm_does_not_need_the_whole_history(name, six_days):
    twin = assert_same(LONG[name](six_days), every_h=12)

    rows = twin.racks[1].rows
    assert rows["time_s"].iloc[-1] - rows["time_s"].iloc[0] <= KEPT_S + RECOVERY_SPAN_S


def test_several_versions_and_racks_are_the_same():
    truth = simulate_racks(coupling_matrix(3), clogged_rack=2)
    assert_same(shift(add_sensor_faults(truth), "temp_inlet_meas", 1.0, 40, rack_id=3), 3)


def test_slow_clogging_is_the_same():
    truth = add_slow_clogging(simulate_truth(n_days=3), loss_per_day=0.1)
    assert_same(add_sensor_faults(truth), every_h=4)


def test_healthy_rack_keeps_only_the_last_hours(measurements):
    _, twin = run_live(measurements, every_h=6)

    rows = twin.racks[1].rows
    assert rows["time_s"].iloc[-1] - rows["time_s"].iloc[0] <= KEPT_S
