import numpy as np
import matplotlib.pyplot as plt
from model.module import module_step
from scripts.one_rack_check import RACK_POWER_DAY, RACK_POWER_NIGHT, AIR_MASS_FLOW, HEAT_CAPACITANCE, TEMP_SUPPLY, STEP, N_DAYS, RACK_TEMP_NIGHT

N_RACKS = 8

def module_check():
    t = np.arange(0, N_DAYS * 24 * 3600, STEP)
    hours = t / 3600
    
    outside_temp = 15 + np.sin(2 * np.pi * (t - 9 * 3600) / 86400) * 7

    columns = []
    for i in range(N_RACKS):
        local_hours = (hours - i) % 24
        column = np.where((local_hours >= 8) & (local_hours < 20), RACK_POWER_DAY, RACK_POWER_NIGHT)
        columns.append(column)
    it_heat = np.column_stack(columns)   # shape (len(t), 8): row = time step, column = rack

    m_dot = np.full(N_RACKS, AIR_MASS_FLOW)          # same air flow for every rack
    temps = np.full(N_RACKS, float(RACK_TEMP_NIGHT))   # start: all racks at night equilibrium
    temps_history = []
    power_history = []

    for k in range(len(t)):
        temps, power = module_step(temps, outside_temp[k], TEMP_SUPPLY, it_heat[k], m_dot, HEAT_CAPACITANCE, STEP)
        temps_history.append(temps)
        power_history.append(power)

    temps_history = np.array(temps_history)

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    for i in range(N_RACKS):
        ax1.plot(hours, temps_history[:, i], label=f"rack {i + 1}")
    ax1.set_ylabel("Return air temp [degC]")
    ax1.legend(ncol=4, fontsize=8)
    ax1.grid(True)

    ax2.plot(hours, np.array(power_history) / 1000)
    ax2.set_ylabel("Device electric power [kW]")
    ax2.set_xlabel("Time [h]")
    ax2.grid(True)
    plt.tight_layout()
    plt.show()

    
if __name__ == "__main__":
    module_check()