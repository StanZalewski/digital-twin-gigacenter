
import numpy as np
import matplotlib.pyplot as plt
from model.module import module_step 
from model.cooling import MAX_COOL_PWR
from scripts.one_rack_check import RACK_POWER_DAY, RACK_POWER_NIGHT, AIR_MASS_FLOW, HEAT_CAPACITANCE, TEMP_SUPPLY, STEP, N_DAYS, RACK_TEMP_NIGHT


N_RACKS = 8
N_MODULES = round(1e9 / MAX_COOL_PWR)   # 1 GW installed IT capacity, about 8 333 modules (assumption)



def hall_check():

    t = np.arange(0, N_DAYS * 24 * 3600, STEP)
    hours = t / 3600
    outside_temp = 15 + np.sin(2 * np.pi * (t - 9 * 3600) / 86400) * 7

    rng = np.random.default_rng(42)
    shifts = np.round(rng.normal(0, 1.5, N_MODULES) * 4) / 4   # hours, rounded to 0.25 h
    shift_values, counts = np.unique(shifts, return_counts=True)

    it_total = np.zeros(len(t))
    cooling_total = np.zeros(len(t))

    for shift, count in zip(shift_values, counts):
        columns = []
        for i in range(N_RACKS):
            local_hours = (hours - shift - i) % 24
            column = np.where((local_hours >= 8) & (local_hours < 20), RACK_POWER_DAY, RACK_POWER_NIGHT)
            columns.append(column)
        it_heat = np.column_stack(columns)   # shape (len(t), 8): row = time step, column = rack

        it_total += count * it_heat.sum(axis=1)

        m_dot = np.full(N_RACKS, AIR_MASS_FLOW)          # same air flow for every rack
        temps = np.full(N_RACKS, float(RACK_TEMP_NIGHT))   # start: all racks at night equilibrium
        power_history = []

        for k in range(len(t)):
            temps, power = module_step(temps, outside_temp[k], TEMP_SUPPLY, it_heat[k], m_dot, HEAT_CAPACITANCE, STEP)
            power_history.append(power)

        cooling_total += count * np.array(power_history)


    print("max IT power [MW]:", it_total.max() / 1e6)
    print("max cooling power [MW]:", cooling_total.max() / 1e6)
    plt.plot(hours, it_total / 1e6, label="IT power")
    plt.plot(hours, cooling_total / 1e6, label="Cooling electric power")
    plt.xlabel("Time [h]")
    plt.ylabel("Power [MW]")
    plt.legend()
    plt.grid(True)
    plt.show()
    
    
if __name__ == "__main__":
    hall_check()