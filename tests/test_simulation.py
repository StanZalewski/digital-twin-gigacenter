import pytest
from model.simulation import model_a_step, run_simulation_list_mode, run_simulation_controlled

def test_model_a_step_matches_hand_calculation():
    # Equilibrium: IT heat equals the heat removed by the air, 10 kg/s * C_A * (30 - 22) degC = about 80 504 W,
    # so dT/dt = (Q_IT - m_dot * C_A * (T_r - T_s)) / C = 0 and the return air temperature stays at 30 degC
    assert model_a_step(30, 15, 22, 80504, 10, 1200000, 10)[0] == pytest.approx(30, abs=0.01)

def test_run_simulation_list_mode_matches_hand_calculation():
    return_temp = run_simulation_list_mode(30, [15] * 100, 22, [80504] * 100, 10, 1200000, 10)[0]
    assert return_temp == pytest.approx([30] * 101, abs=0.01)

def test_rack_stays_in_day_equilibrium():
    # Day equilibrium: T_r = T_s + dT = 22 + 10 = 32 degC.
    # Heat removed by the air: 1.4906 kg/s * C_A * (32 - 22) K = about 15 000 W = Q_IT,
    # so dT/dt = 0 and the return air temperature stays at 32 degC
    return_temp = run_simulation_list_mode(32, [15] * 100, 22, [15000] * 100, 1.4906, 200000, 10)[0]
    assert return_temp == pytest.approx([32] * 101, abs=0.01)

def test_rack_stays_in_night_equilibrium():
    # Night equilibrium: T_r = T_s + dT = 22 + 4 = 26 degC.
    # Heat removed by the air: 1.4906 kg/s * C_A * (26 - 22) K = about 6 000 W = Q_IT,
    # so dT/dt = 0 and the return air temperature stays at 26 degC
    return_temp = run_simulation_list_mode(26, [15] * 100, 22, [6000] * 100, 1.4906, 200000, 10)[0]
    assert return_temp == pytest.approx([26] * 101, abs=0.01)

def test_run_simulation_controlled_reaches_reference():
    #comment: feedforward m_dot = 15 000 / (C_A * (32 - 22)) = about 1.49 kg/s,
    #       so T_r goes from 26 degC to T_ref = 32 degC (tau about 133 s, 100 steps = 1000 s)
    temp_return_list, total_pwr_list, m_dot_list = run_simulation_controlled(26, [15] * 100, 22, [15000] * 100, 32, 1.86, 200000, 10)
    assert temp_return_list[-1] == pytest.approx(32, abs=0.01)
    assert m_dot_list == pytest.approx([1.49] * 100, abs=0.01)