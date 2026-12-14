import numpy as np
import matplotlib.pyplot as plt
from model.simulation import run_simulation_list_mode

def day_check():
    step = 10
    t = np.arange(0, 24 * 3600, step)
    IT_heat = 80000 + np.sin(2 * np.pi * t / 86400) * 15000
    outside_temp = 15 + np.sin(2 * np.pi * (t - 9 * 3600) / 86400) * 7
    IT_heat_list = IT_heat.tolist()
    outside_temp_list = outside_temp.tolist()
    return_temp_list, cooling_power_list =  run_simulation_list_mode(30, outside_temp_list, 22, IT_heat_list, 10, 1200000, step)
    hours = t / 3600
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    ax1.plot(hours, return_temp_list[1:])
    ax1.set_ylabel("Return air temp [degC]")
    ax2.plot(hours, cooling_power_list)
    ax2.set_ylabel("Cooling electric power [W]")
    ax2.set_xlabel("Time [h]")
    plt.show()


if __name__ == "__main__":
    day_check()