import pytest
import numpy as np
from model.cooling import heat_dissipation_grav, heat_dissipation_comp, comp_heat_array, compressor_power_usage, fan_power_usage, total_pwr_usage, M_DOT_MAX, MAX_EVAPORATOR_FAN_PWR, MAX_CONDENSER_FAN_PWR

def test_heat_dissipation_gravity_matches_hand_calculation_for_winter():
    # Outside temp 10 degC, return air temp 30 degC, air mass flow rate 10 kg/s -> about 130 819 W (checked by hand)
    assert heat_dissipation_grav(10, 30, 10) == pytest.approx(130819, abs=1)

def test_heat_dissipation_grav_matches_hand_calculation_for_summer():
    # Outside temp 35 degC, return air temp 30 degC, air mass flow rate 10 kg/s -> about -32.704,75 W (checked by hand) should be clamped to 0 by function
    assert heat_dissipation_grav(35, 30, 10) == pytest.approx(0, abs=1)

def test_heat_dissipation_comp_matches_hand_calculation_for_winter():
    # Outside temp 10 degC, return air temp 30 degC, supply air temp 20 degC, air mass flow rate 10 kg/s -> about -30 189 W (checked by hand) should be clamped to 0 by function
    assert heat_dissipation_comp(10, 30, 20, 10) == pytest.approx(0)

def test_heat_dissipation_comp_matches_hand_calculation_for_spring():
    # Outside temp 20 degC, return air temp 30 degC, supply air temp 18 degC, air mass flow rate 10 kg/s -> about 55 346.5 W (checked by hand) should be clamped to 0 by function
    assert heat_dissipation_comp(20, 30, 18, 10) == pytest.approx(55346.5, abs=1)

def test_heat_dissipation_comp_matches_hand_calculation_for_summer():
    # Outside temp 35 degC, return air temp 30 degC, supply air temp 20 degC, air mass flow rate 10 kg/s -> about 100 630.0 W (checked by hand)
    assert heat_dissipation_comp(35, 30, 20, 10) == pytest.approx(100630.0, abs=1)

def test_comp_heat_array_matches_scalar_version():
    temp_outside = np.array([18, 18, 18, 18, 35])
    temp_return = np.array([26, 30, 32, 34, 30])
    m_dot = np.array([0.6, 1.2, 1.49, 1.86, 1.0])
    result = comp_heat_array(temp_outside, temp_return, 22, m_dot)
    expected = [heat_dissipation_comp(to, tr, 22, m) for to, tr, m in zip(temp_outside, temp_return, m_dot)]
    assert result == pytest.approx(expected)

def test_compressor_power_usage_matches_hand_calculation():
    # 55 346,5 W ciepła / COP_COMP 2,4 → ok. 23 061 W
    assert compressor_power_usage(55346.5, 2.4) == pytest.approx(23061.041, abs=0.001)

def test_fan_power_usage_matches_hand_calculation_max_power():
    # full fan power usage for m_dot_max => MAX_EVAPORATOR_FAN_PWR W
    assert fan_power_usage(M_DOT_MAX) == pytest.approx(MAX_EVAPORATOR_FAN_PWR, abs=1)

def test_fan_power_usage_matches_hand_calculation_medium_power():
    # medium fan power usage for m_dot_max/2 => MAX_EVAPORATOR_FAN_PWR/8 W
    assert fan_power_usage(M_DOT_MAX/2) == pytest.approx(MAX_EVAPORATOR_FAN_PWR/8, abs=1)

def test_fan_power_usage_matches_hand_calculation_outside_range():
    # outside range fan on positive side power usage for m_dot_max => MAX_EVAPORATOR_FAN_PWR W
    with pytest.raises(ValueError, match="Value error"):
            fan_power_usage(M_DOT_MAX+1)

def test_fan_power_usage_matches_hand_calculation_outside_pos_range():
    # outside range fan on negative side power usage for m_dot_max => MAX_EVAPORATOR_FAN_PWR W
    with pytest.raises(ValueError, match="Value error"):
            fan_power_usage(-1)

def test_total_pwr_usage_matches_hand_calculation():
    # 120 000 W of heat dissipation, M_DOT_MAX air mass flow rate => about 50 600 W (checked by hand)
    assert total_pwr_usage(120000, M_DOT_MAX) == pytest.approx(50600, abs=200)

