from model.steady_state import C_A
EFFICIENCY_HEAT_DUMP = 0.65 #assumption specified in paper no.6 subchapter 5.1


def heat_dissipation(temp_outside, temp_return, air_mass_flow_rate):
    if (temp_outside >= temp_return):
        return 0
    else:
        return EFFICIENCY_HEAT_DUMP * air_mass_flow_rate * C_A * (temp_return - temp_outside)
