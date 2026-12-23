import numpy as np
import matplotlib.pyplot as plt
from model.simulation import run_simulation_controlled
from model.cooling import RACK_M_DOT_MAX
from model.control import PIController

# Rack parameters (assumptions, see docs/model_A.md)
RACK_POWER_DAY = 15000     # W
RACK_POWER_NIGHT = 6000    # W
HEAT_CAPACITANCE = 200000  # J/K
TEMP_SUPPLY = 22           # degC
TEMP_REF = 32              # degC
STEP = 10                  # s
N_DAYS = 2

# Control parameters
K_P = 0.15    # (kg/s)/K, lambda tuning: 1 / (10 K / 1.49 kg/s), assumption
K_I = 0.001   # (kg/s)/(K*s), K_P / tau with tau about 133 s, assumption


def rack_check():
    t = np.arange(0, N_DAYS * 24 * 3600, STEP)
    hours = t / 3600
    IT_heat = np.where((hours % 24 >= 8) & (hours % 24 < 20), RACK_POWER_DAY, RACK_POWER_NIGHT)
    outside_temp = 15 + np.sin(2 * np.pi * (t - 9 * 3600) / 86400) * 7
    IT_heat_list = IT_heat.tolist()
    outside_temp_list = outside_temp.tolist()
    pi = PIController(K_P, K_I, RACK_M_DOT_MAX)

    return_temp_list, total_pwr_list, m_dot_list = run_simulation_controlled(TEMP_REF, outside_temp_list, TEMP_SUPPLY, IT_heat_list, TEMP_REF, RACK_M_DOT_MAX, HEAT_CAPACITANCE, STEP, it_heat_estimate_list=(0.8 * IT_heat),  pi_controller=pi)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True)
    ax1.plot(hours, return_temp_list[1:])
    ax1.axhline(TEMP_REF, linestyle="--", color="gray")
    ax1.set_ylabel("Return air temp [degC]")
    ax2.plot(hours, m_dot_list)
    ax2.set_ylabel("Air mass flow [kg/s]")
    ax3.plot(hours, total_pwr_list)
    ax3.set_ylabel("Cooling electric power [W]")
    ax3.set_xlabel("Time [h]")
    fig.tight_layout()
    plt.show()

if __name__ == "__main__":
    rack_check()
    