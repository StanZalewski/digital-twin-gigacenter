import pytest
from model.room_dynamics import room_temp_dynamics, euler_loop

def test_temp_rate_matches_hand_calculation():
    # 150 kW of IT heat, air mass flow rate of 10 kg/s, return air temp of 28.1351 degC, supply air temp of 18 degC, and heat capactiance of 1.2e6 J/K -> about 0.04 degC/s (checked by hand)
    assert room_temp_dynamics(28.1351, 18, 150000, 10, 1200000) == pytest.approx(0.04, abs=0.001)


def test_temp_rate_rejects_zero_heat_capacitance():
    # No heat capacitance is physically meaningless, so the function must raise
    with pytest.raises(ValueError, match="No heat capacitance"):
        room_temp_dynamics(28.1351, 18, 150000, 10, 0)

def test_euler_loop_matches_hand_calculation():
    # Starting temp 18 end temp 27.94, 100kW 10 kg/s, C = 1,2e6 J/K, dt = 10 s, 200 steps
    assert euler_loop(18, 18,10, [100000] * 200, 10, 1200000)[2] == pytest.approx(19.60, abs=0.01) and euler_loop(18, 18,10, [100000] * 200, 10, 1200000)[-1] == pytest.approx(27.94, abs=0.01)

    