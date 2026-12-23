import pytest

from data.drift import DRIFT_START_S, FLOW_LOSS, add_flow_drift
from data.generate import add_sensor_faults, simulate_truth
from model.steady_state import C_A


def test_clogged_filter_lowers_air_flow_but_not_fan_speed():
    measurements = add_sensor_faults(add_flow_drift(simulate_truth()))
    is_after = measurements["time_s"] >= DRIFT_START_S

    mean_before = measurements[~is_after].mean()
    mean_after = measurements[is_after].mean()

    flow_ratio = mean_after["air_mass_flow_meas"] / mean_before["air_mass_flow_meas"]
    fan_ratio = mean_after["fan_speed_meas"] / mean_before["fan_speed_meas"]
    assert flow_ratio == pytest.approx(1 - FLOW_LOSS, abs=0.01)
    assert fan_ratio == pytest.approx(1, abs=0.01)


def test_heat_balance_holds_for_measured_signals():
    # Day: heat = flow * C_A * (T_return - T_supply) = 1.4906 * 1006.3 * 10 = about 15 000 W
    measurements = add_sensor_faults(simulate_truth())
    is_steady_day = measurements["time_s"].between(10 * 3600, 19 * 3600)
    mean = measurements[is_steady_day].mean()

    temp_rise = mean["temp_return_meas"] - mean["temp_supply_meas"]
    heat = mean["air_mass_flow_meas"] * C_A * temp_rise

    assert heat == pytest.approx(mean["it_heat_meas"], rel=0.02)
