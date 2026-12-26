import numpy as np

from model.cooling import comp_heat_array, total_pwr_usage
from model.room_dynamics import room_step


def module_power(temp_outside, temp_return_list, temp_supply, m_dot_list):
    m_dot_total = np.sum(m_dot_list)
    comp_heat = np.sum(comp_heat_array(temp_outside, temp_return_list, temp_supply, m_dot_list))
    return total_pwr_usage(comp_heat, m_dot_total)


def module_step(temp_return_array, temp_outside, temp_supply, it_heat_array, m_dot_array, heat_capacitance, step):
    temp_return_next = room_step(temp_return_array, temp_supply, step, it_heat_array, m_dot_array, heat_capacitance)
    power = module_power(temp_outside, temp_return_array, temp_supply, m_dot_array)
    return temp_return_next, power