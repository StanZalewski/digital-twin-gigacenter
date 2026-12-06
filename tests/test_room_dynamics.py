import pytest
from model.room_dynamics import room_temp_dynamics

def test_temp_rate_matches_hand_calculation():
    # 150 kW of IT heat, air mass flow rate of 10 kg/s, return air temp of 28.1351 degC, supply air temp of 18 degC, and heat capactiance of 1.2e6 J/K -> about 0.04 degC/s (checked by hand)
    assert room_temp_dynamics(28.1351, 18, 150000, 10, 1200000) == pytest.approx(0.04, abs=0.001)


def test_temp_rate_rejects_zero_heat_capacitance():
    # No heat capacitance is physically meaningless, so the function must raise
    with pytest.raises(ValueError, match="No heat capacitance"):
        room_temp_dynamics(28.1351, 18, 150000, 10, 0)

