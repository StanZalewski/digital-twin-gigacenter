import numpy as np
from model.steady_state import C_A

EFFICIENCY_HEAT_DUMP = 0.65                     # -, heat pipe heat exchange effectiveness, manufacturer minimum 65 % ([6] sec. 5.1), assumed constant
T_R_MAX = 35                                    # degC, upper limit of return air temperature ([6] sec. 5.3)
T_S_MAX = 27                                    # degC, upper limit of supply air temperature ([6] sec. 5.3)
MAX_COOL_PWR = 120000                           # W, maximum cooling capacity of one IHPC device ([6] sec. 5.1)
RACKS_PER_DEVICE = 8                            # racks served by one IHPC device, assumption (see docs/model_A.md)
MAX_COOL_PWR_RACK = MAX_COOL_PWR / RACKS_PER_DEVICE  # W, cooling capacity per rack (15 kW), assumption: device capacity shared equally
MAX_EVAPORATOR_FAN_PWR = 3500                   # W, input power of one evaporator fan ([6] sec. 5.1), assumed to be at full speed
EVAPORATOR_FAN_IN_SYSTEM = 2                    # evaporator fans per device, derived from the 50.6 kW max input power ([6] sec. 5.1), assumption
MAX_CONDENSER_FAN_PWR = 5500                    # W, input power of one condenser fan ([6] sec. 5.1), assumed to be at full speed
CONDENSER_FAN_IN_SYSTEM = 2                     # condenser fans per device, derived from the 50.6 kW max input power ([6] sec. 5.1), assumption
MAX_COMP_PWR = 10900                            # W, input power of one compressor ([6] sec. 5.1)
COMP_IN_SYSTEM = 3                              # compressors per device, one per DX sub-system ([6] sec. 5.1)

COP_COMP = MAX_COOL_PWR / (COMP_IN_SYSTEM * MAX_COMP_PWR)  # -, compressor-only COP at full load (about 3.67), in reality it falls as outdoor temperature rises ([6] sec. 5.3)
M_DOT_MAX = MAX_COOL_PWR / (C_A * (T_R_MAX - T_S_MAX))  # kg/s, max air mass flow per device (about 14.9), from eq. (A4) in [6] Appendix A
RACK_M_DOT_MAX = MAX_COOL_PWR_RACK / (C_A * (T_R_MAX - T_S_MAX))  # kg/s, max air mass flow per rack (about 1.86), same equation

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

def comp_heat_array(temp_outside, temp_return, temp_supply, m_dot):
    # works on numpy arrays of any shape, no Python loop
    total = heat_dissipation(temp_return, temp_supply, m_dot)
    free = np.where(temp_outside < temp_return, EFFICIENCY_HEAT_DUMP * m_dot * C_A * (temp_return - temp_outside), 0)
    return np.maximum(total - free, 0)

def compressor_power_usage(heat_dissipation, cop_compressor = COP_COMP):
    return heat_dissipation / cop_compressor

def fan_power_usage(air_mass_flow_rate, max_fan_power=MAX_EVAPORATOR_FAN_PWR ):
    if  air_mass_flow_rate < 0 or air_mass_flow_rate > M_DOT_MAX:
        raise ValueError("Value error")
    return max_fan_power * (air_mass_flow_rate / M_DOT_MAX)**3

def total_pwr_usage(comp_heat, air_mass_flow_rate):
    return compressor_power_usage(comp_heat) + CONDENSER_FAN_IN_SYSTEM * fan_power_usage(air_mass_flow_rate, MAX_CONDENSER_FAN_PWR) + EVAPORATOR_FAN_IN_SYSTEM * fan_power_usage(air_mass_flow_rate, MAX_EVAPORATOR_FAN_PWR)

