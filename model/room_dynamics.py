from model.steady_state import C_A



def room_temp_dynamics(return_air_temp, supply_air_temp, IT_heat_generation, air_mass_flow_rate, heat_capacitance):
    if heat_capacitance <= 0:
        raise ValueError("No heat capacitance")
    else:
        temp_rate = (IT_heat_generation - air_mass_flow_rate * C_A * (return_air_temp - supply_air_temp)) / heat_capacitance
    return temp_rate


def room_step(return_air_temp, supply_air_temp, step, IT_heat_generation, air_mass_flow_rate, heat_capacitance):
    return_air_temp = return_air_temp + room_temp_dynamics(return_air_temp, supply_air_temp, IT_heat_generation, air_mass_flow_rate, heat_capacitance) * step
    return return_air_temp

def euler_loop(return_air_temp, supply_air_temp, step, IT_heat_generation_list, air_mass_flow_rate, heat_capacitance):
    listTemps = []
    listTemps.append(return_air_temp)
    for i in range(len(IT_heat_generation_list)):
        listTemps.append(room_step(listTemps[i], supply_air_temp, step, IT_heat_generation_list[i], air_mass_flow_rate, heat_capacitance))
    return listTemps

