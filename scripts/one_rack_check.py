import numpy as np
import matplotlib.pyplot as plt
from model.simulation import run_simulation_list_mode
from model.steady_state import temp_rise

# Rack parameters (assumptions, see docs/model_A.md)
RACK_POWER_DAY = 15000     # W
RACK_POWER_NIGHT = 6000    # W
AIR_MASS_FLOW = 1.4906     # kg/s
HEAT_CAPACITANCE = 200000  # J/K
TEMP_SUPPLY = 22           # degC
STEP = 10                  # s
N_DAYS = 2

RACK_TEMP_DAY = TEMP_SUPPLY + temp_rise(RACK_POWER_DAY, AIR_MASS_FLOW)
RACK_TEMP_NIGHT = TEMP_SUPPLY + temp_rise(RACK_POWER_NIGHT, AIR_MASS_FLOW)


def rack_check():
    t = np.arange(0, N_DAYS * 24 * 3600, STEP)
    hours = t / 3600
    IT_heat = np.where((hours % 24 >= 8) & (hours % 24 < 20), RACK_POWER_DAY, RACK_POWER_NIGHT)
    outside_temp = 15 + np.sin(2 * np.pi * (t - 9 * 3600) / 86400) * 7
    IT_heat_list = IT_heat.tolist()
    outside_temp_list = outside_temp.tolist()

    return_temp_list, cooling_power_list =  run_simulation_list_mode(RACK_TEMP_NIGHT, outside_temp_list, TEMP_SUPPLY, IT_heat_list, AIR_MASS_FLOW, HEAT_CAPACITANCE, STEP)

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    ax1.plot(hours, return_temp_list[1:], label="simulation")
    ax1.axhline(RACK_TEMP_DAY, linestyle="--", color="gray", label="expected day")
    ax1.axhline(RACK_TEMP_NIGHT, linestyle=":", color="gray", label="expected night")
    ax1.set_ylabel("Return air temp [degC]")
    ax1.legend()
    ax2.plot(hours, cooling_power_list)
    ax2.set_ylabel("Cooling electric power [W]")
    ax2.set_xlabel("Time [h]")
    plt.show()

if __name__ == "__main__":
    rack_check()