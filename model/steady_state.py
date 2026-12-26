C_A = 1006.3      # Heat capacity of the air at 25°C and 1 atm [J/(kg*K)]

#from formula doc 6 appendix A (T_r - T_s) = Q_dot_IT/(C_a*m_dot_a) 
def temp_rise(IT_heat_generation_rate, air_mass_flow_rate):
    if air_mass_flow_rate == 0:
            raise ValueError("No air flow")
    temp_change = IT_heat_generation_rate / (C_A * air_mass_flow_rate)
    return temp_change
