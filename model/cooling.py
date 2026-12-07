from model.steady_state import C_A

EFFICIENCY_HEAT_DUMP = 0.65                     #assumption specified in paper no.6 subchapter 5.1
COP = 2.4                                       # coeficient of performance typicaly 2.4 - 4 for 120kW of max thermal cooling power with 50,6kW max power used.
MAX_FAN_POWER = 3500                            #W, assumption specified in paper no.6 subchapter 5.1
MAX_COOLING_POWER = 120000                      #W, asssumption specified in paper no.6 subchapter 5.1
T_R_MAX = 35                                    #C, assumption specified in paper no.6 subchapter 5.3
T_S_MAX = 27                                    #C, assumption specified in paper no.6 subchapter 5.3

M_DOT_MAX = MAX_COOLING_POWER / (C_A * (T_R_MAX - T_S_MAX))


def heat_dissipation(temp_heated, temp_cooled, air_mass_flow_rate):
    return air_mass_flow_rate * C_A * (temp_heated - temp_cooled)

def heat_dissipation_grav(temp_outside, temp_return, air_mass_flow_rate):
    if (temp_outside >= temp_return):
        return 0
    else:
        return EFFICIENCY_HEAT_DUMP * heat_dissipation(temp_return, temp_outside, air_mass_flow_rate)

def heat_dissipation_comp(temp_outside, temp_return, temp_supply, air_mass_flow_rate):
    comp_heat = heat_dissipation(temp_return, temp_supply, air_mass_flow_rate) - heat_dissipation_grav(temp_outside, temp_return, air_mass_flow_rate)
    if (comp_heat < 0):
        return 0
    else:
        return comp_heat

def compressor_power_usage(heat_dissipation):
    return heat_dissipation / COP

def fan_power_usage(air_mass_flow_rate):
    if  air_mass_flow_rate < 0 or air_mass_flow_rate > M_DOT_MAX:
        raise ValueError("Value error")
    return MAX_FAN_POWER * (air_mass_flow_rate / M_DOT_MAX)**3