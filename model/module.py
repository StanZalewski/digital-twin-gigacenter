import numpy as np

from model.cooling import heat_dissipation_comp, total_pwr_usage
from model.room_dynamics import room_step


def module_power(temp_outside, temp_return_list, temp_supply, m_dot_list):
    m_dot_total = np.sum(m_dot_list)
    
    comp_heat = 0
    for temp_return, m_dot in zip(temp_return_list, m_dot_list):
        comp_heat += heat_dissipation_comp(temp_outside, temp_return, temp_supply, m_dot)
   
    return total_pwr_usage(comp_heat, m_dot_total)


def module_step(temp_return_array, temp_outside, temp_supply, it_heat_array, m_dot_array, heat_capacitance, step):
    temp_return_next = room_step(temp_return_array, temp_supply, step, it_heat_array, m_dot_array, heat_capacitance)
    power = module_power(temp_outside, temp_return_array, temp_supply, m_dot_array)
    return temp_return_next, power