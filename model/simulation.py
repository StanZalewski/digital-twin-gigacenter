from model.cooling import heat_dissipation_comp, total_pwr_usage, M_DOT_MAX
from model.room_dynamics import room_step
from model.control import feedforward_mass_flow

def model_a_step(temp_return, temp_outside, temp_supply, it_heat, air_mass_flow_rate, heat_capacitance, step):
    if air_mass_flow_rate < 0:
        raise ValueError("Value error - air_mass_flow_rate cannot be negative")
    elif air_mass_flow_rate > M_DOT_MAX:
        air_mass_flow_rate = M_DOT_MAX
    heat_dissipation = heat_dissipation_comp(temp_outside, temp_return, temp_supply, air_mass_flow_rate)
    total_power = total_pwr_usage(heat_dissipation, air_mass_flow_rate)

    return_air_temp = room_step(temp_return, temp_supply, step, it_heat, air_mass_flow_rate, heat_capacitance)
    return return_air_temp, total_power


def run_simulation_list_mode(temp_return_start, temp_outside_list, temp_supply, it_heat_list, air_mass_flow_rate, heat_capacitance, step):
    if len(temp_outside_list) != len(it_heat_list):
        raise ValueError("ValueError - lenght of temp_outside_list and it_heat_list must be the same")
    total_pwr_list = []
    temp_return_list = []
    temp_return_list.append(temp_return_start)

    for i in range(len(temp_outside_list)):
        temp_return, total_power = model_a_step(temp_return_list[i], temp_outside_list[i], temp_supply, it_heat_list[i], air_mass_flow_rate, heat_capacitance, step)
        temp_return_list.append(temp_return)
        total_pwr_list.append(total_power)

    return temp_return_list, total_pwr_list

def run_simulation_controlled(temp_return_start, temp_outside_list, temp_supply, it_heat_list, temp_ref, m_dot_max, heat_capacitance, step, it_heat_estimate_list=None, pi_controller=None):
    if len(temp_outside_list) != len(it_heat_list):
        raise ValueError("ValueError - lenght of temp_outside_list and it_heat_list must be the same")
    temp_return_list = [temp_return_start]
    total_pwr_list = []
    m_dot_list = []
    if it_heat_estimate_list is None:
        controller_heat_list = it_heat_list
    else:
        controller_heat_list = it_heat_estimate_list

    for i in range(len(temp_outside_list)):
        m_dot = feedforward_mass_flow(controller_heat_list[i], temp_ref, temp_supply, m_dot_max)
        if pi_controller is not None:
            m_dot = m_dot + pi_controller.correction(temp_return_list[i], temp_ref, step)
            if m_dot < 0:
                m_dot = 0
            elif m_dot > m_dot_max:
                m_dot = m_dot_max
        temp_return, total_power = model_a_step(temp_return_list[i], temp_outside_list[i], temp_supply, it_heat_list[i], m_dot, heat_capacitance, step)
        temp_return_list.append(temp_return)
        total_pwr_list.append(total_power)
        m_dot_list.append(m_dot)
    return temp_return_list, total_pwr_list, m_dot_list