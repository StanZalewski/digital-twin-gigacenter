import pytest
import numpy as np

from model.module import module_power, module_step


def test_module_fan_power_uses_total_air_flow():
    # 15 degC is below the free cooling threshold (about 16.6 degC), so compressors are off and only fans use power
    temp_return_array = np.array([32] * 8)
    m_dot_array = np.array([1.4906] * 8)
    power = module_power(15, temp_return_array, 22, m_dot_array)
    assert power == pytest.approx(9216, rel=1e-3)


def test_module_step_racks_reach_own_equilibrium():
    it_heat = np.array([15000] * 4 + [6000] * 4)
    m_dot = np.array([1.4906] * 8)
    temps = np.array([26.0] * 8)
    for _ in range(1000):
        temps, power = module_step(temps, 15, 22, it_heat, m_dot, 200000, 10)
    assert temps == pytest.approx([32] * 4 + [26] * 4, abs=0.01)