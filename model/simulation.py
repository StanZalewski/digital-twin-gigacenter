from model.cooling import heat_dissipation_comp, total_pwr_usage, M_DOT_MAX
from model.room_dynamics import room_step

def model_a_step(temp_return, temp_outside, temp_supply, it_heat, air_mass_flow_rate, heat_capacitance, step):
    if air_mass_flow_rate < 0:
        raise ValueError("Value error")
    elif air_mass_flow_rate > M_DOT_MAX:
        air_mass_flow_rate = M_DOT_MAX
    heat_dissipation = heat_dissipation_comp(temp_outside, temp_return, temp_supply, air_mass_flow_rate)
    total_power = total_pwr_usage(heat_dissipation, air_mass_flow_rate)

    return_air_temp = room_step(temp_return, temp_supply, step, it_heat, air_mass_flow_rate, heat_capacitance)
    return return_air_temp, total_power

