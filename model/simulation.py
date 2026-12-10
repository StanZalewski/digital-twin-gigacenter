from model.cooling import heat_dissipation_comp, total_pwr_usage, M_DOT_MAX
from model.room_dynamics import room_step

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