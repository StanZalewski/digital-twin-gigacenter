
n_fc = 0          # Speed of the condenser fan [r/min]
n_fe = 0          # Speed of the evaporator fan [r/min]
n_c = 0           # Speed of the compressor [r/min]

T_s = 0           # Supply air temperature [°C]
T_r = 0           # Return air temperature [°C]

Q_dot_IT = 0      # Heat generation rate of the IT equipment [W]
C_a = 1006.3      # Heat capacity of the air at 25°C and 1 atm [J/(kg*K)]
m_dot_a = 0       # Mass flow rate of the air [kg/s]




def temp_rise(IT_heat_generation_rate, air_mass_flow_rate):

    if air_mass_flow_rate == 0:
            raise ValueError("No air flow")
    
    temp_change = IT_heat_generation_rate / (C_a * air_mass_flow_rate)
    return temp_change


