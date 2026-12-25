import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from model.surrogate import make_dataset, split_by_time, fit_surrogate, rmse, predict_physical, simulate_surrogate, SECONDS_PER_DAY 
from scripts.one_rack_check import AIR_MASS_FLOW, HEAT_CAPACITANCE, TEMP_SUPPLY, STEP
from model.room_dynamics import euler_loop

def surrogate_check():
    df = pd.read_csv("data/generated/truth.csv")
    X, y = make_dataset(df)
    X_train, X_test, y_train, y_test = split_by_time(X, y, df["time_s"].iloc[:-1])

    model = fit_surrogate(X_train, y_train)
    print("coefficients:", model.coef_)
    print("intercept:", model.intercept_)
    print("RMSE day 2:", rmse(y_test, model.predict(X_test)))

    df = pd.read_csv("data/generated/measurements.csv")
    df = df.rename(columns={"temp_return_meas": "temp_return", "it_heat_meas": "it_heat", "temp_outside_meas": "temp_outside"})
    X, y = make_dataset(df)
    ok = X.notna().all(axis=1) & y.notna()
    X = X[ok]
    y = y[ok]
    time_s = df["time_s"].iloc[:-1][ok]
    X_train, X_test, y_train, y_test = split_by_time(X, y, time_s)
    
    model = fit_surrogate(X_train, y_train)
    print("coefficients:", model.coef_)
    print("intercept:", model.intercept_)
    print("RMSE day 2:", rmse(y_test, model.predict(X_test)))


    pred_physics = predict_physical(X_test, TEMP_SUPPLY, AIR_MASS_FLOW, HEAT_CAPACITANCE, STEP)  
    print("RMSE physics day 2:", rmse(y_test, pred_physics))

    truth = pd.read_csv("data/generated/truth.csv")
    truth_day2 = truth[truth["time_s"] >= SECONDS_PER_DAY]
    meas_day2 = df[df["time_s"] >= SECONDS_PER_DAY]
    temp_start = truth_day2["temp_return"].iloc[0]
    it_heat = meas_day2["it_heat"].to_numpy()
    temp_outside = meas_day2["temp_outside"].to_numpy()
    sim_surrogate = simulate_surrogate(model, temp_start, it_heat, temp_outside)
    sim_physics = euler_loop(temp_start, TEMP_SUPPLY, STEP, it_heat, AIR_MASS_FLOW, HEAT_CAPACITANCE)
    print("Free-run RMSE surrogate:", rmse(np.array(sim_surrogate)[:-1], truth_day2["temp_return"].to_numpy()))
    print("Free-run RMSE physics:", rmse(np.array(sim_physics)[:-1], truth_day2["temp_return"].to_numpy()))


    hours = truth_day2["time_s"].to_numpy() / 3600
    plt.plot(hours, truth_day2["temp_return"], label="Truth")
    plt.plot(hours, np.array(sim_physics)[:-1], label="Physics (free-run)")
    plt.plot(hours, np.array(sim_surrogate)[:-1], label="Surrogate (free-run)")
    plt.xlabel("Time [h]")
    plt.ylabel("Return air temperature [°C]")
    plt.title("Day 2: physics vs surrogate, no temperature measurements")
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    surrogate_check()