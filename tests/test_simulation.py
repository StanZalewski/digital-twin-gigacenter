import pytest
from model.simulation import model_a_step, run_simulation_list_mode

def test_model_a_step_matches_hand_calculation():
    # Equilibrium: IT heat equals the heat removed by the air, 10 kg/s * C_A * (30 - 22) degC = about 80 504 W,
    # so dT/dt = (Q_IT - m_dot * C_A * (T_r - T_s)) / C = 0 and the return air temperature stays at 30 degC
    assert model_a_step(30, 15, 22, 80504, 10, 1200000, 10)[0] == pytest.approx(30, abs=0.01)

def test_run_simulation_list_mode_matches_hand_calculation():
    return_temp = run_simulation_list_mode(30, [15] * 100, 22, [80504] * 100, 10, 1200000, 10)[0]
    assert return_temp == pytest.approx([30] * 101, abs=0.01)
