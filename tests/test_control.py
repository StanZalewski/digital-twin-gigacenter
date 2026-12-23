import pytest
from model.control import feedforward_mass_flow,  PIController

def test_feedforward_mass_flow_day():
    # Day: m_dot = Q_IT / (C_A * (T_ref - T_s)) = 15 000 / (1006.3 * (32 - 22)) = about 1.49 kg/s
    assert feedforward_mass_flow(15000, 32, 22) == pytest.approx(1.49, abs=0.01)

def test_feedforward_mass_flow_night():
    # Night: 6 000 / (1006.3 * 10) = about 0.596 kg/s, i.e. 0.4 of the day flow, so fans use about 16x less power
    assert feedforward_mass_flow(6000, 32, 22) == pytest.approx(0.596, abs=0.001)

def test_feedforward_mass_flow_is_clipped_to_max():
    # 30 000 W would need about 2.98 kg/s, which is above the rack limit of 1.86 kg/s, so m_dot is clipped to the limit
    assert feedforward_mass_flow(30000, 32, 22, 1.86) == pytest.approx(1.86)

def test_feedforward_mass_flow_value_error():   
    with pytest.raises(ValueError, match="Value error"):
        feedforward_mass_flow(30000, 32, 32, 1.86)

def test_PIController():
    PI = PIController(0.1, 0.01, 1.86)   
    for _ in range(10):
        result = PI.correction(33, 32, 10)
    assert result == pytest.approx(1.1)