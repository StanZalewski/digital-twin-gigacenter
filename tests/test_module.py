import pytest

from model.module import module_power


def test_module_fan_power_uses_total_air_flow():
    # 15 degC is below the free cooling threshold (about 16.6 degC), so compressors are off and only fans use power
    temp_return_list = [32]*8
    m_dot_list = [1.4906]*8
    power = module_power(15, temp_return_list, 22, m_dot_list)
    assert power == pytest.approx(9216, rel=1e-3)