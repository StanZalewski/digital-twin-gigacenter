from model.steady_state import C_A
EFFICIENCY_HEAT_DUMP = 0.65 #assumption specified in paper no.6 subchapter 5.1
COP = 2.4 # coeficient of performance typicaly 2.4 - 4 for 120kW of max thermal cooling power with 50,6kW max power used.

def heat_dissipation_grav(temp_outside, temp_return, air_mass_flow_rate):
    if (temp_outside >= temp_return):
        return 0
    else:
        return EFFICIENCY_HEAT_DUMP * air_mass_flow_rate * C_A * (temp_return - temp_outside)

def heat_dissipation_comp(temp_outside, temp_return, temp_supply, air_mass_flow_rate):
    comp_heat = air_mass_flow_rate * C_A * (temp_return - temp_supply) - heat_dissipation_grav(temp_outside, temp_return, air_mass_flow_rate)
    if (comp_heat < 0):
        return 0
    else:
        return comp_heat

def compressor_power_usage(heat_dissipation):
    return heat_dissipation / COP
