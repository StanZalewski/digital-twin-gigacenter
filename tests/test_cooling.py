import pytest
from model.cooling import heat_dissipation_grav, heat_dissipation_comp, compressor_power_usage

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

def test_compressor_power_usage_matches_hand_calculation():
    # 55 346,5 W ciepła / COP 2,4 → ok. 23 061 W
    assert compressor_power_usage(55346.5) == pytest.approx(23061.041, abs=0.001)