import numpy as np

from model.cooling import heat_dissipation_comp, total_pwr_usage


def module_power(temp_outside, temp_return_list, temp_supply, m_dot_list):
    m_dot_total = np.sum(m_dot_list)
    
    comp_heat = 0
    for temp_return, m_dot in zip(temp_return_list, m_dot_list):
        comp_heat += heat_dissipation_comp(temp_outside, temp_return, temp_supply, m_dot)
   
    return total_pwr_usage(comp_heat, m_dot_total)