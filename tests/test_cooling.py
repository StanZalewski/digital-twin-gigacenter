import pytest
from model.cooling import heat_dissipation

def test_heat_dissipation_matches_hand_calculation_for_winter():
    # Outside temp 10 degC, return air temp 30 degC, air mass flow rate 10 kg/s -> about 130 819 W (checked by hand)
    assert heat_dissipation(10, 30, 10) == pytest.approx(130819, abs=1)

def test_heat_dissipation_matches_hand_calculation_for_summer():
    # Outside temp 35 degC, return air temp 30 degC, air mass flow rate 10 kg/s -> about -32.704,75 W (checked by hand) should be clamped to 0 by function
    assert heat_dissipation(35, 30, 10) == pytest.approx(0, abs=1)