import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from model.room_dynamics import room_step

FEATURES = ["temp_return", "it_heat", "temp_outside"]
SECONDS_PER_DAY = 24 * 3600


def make_dataset(df):
    X = df[FEATURES]
    y = df["temp_return"].shift(-1)
    
    X = X.iloc[:-1]
    y = y.iloc[:-1]
    return X, y


def split_by_time(X, y, time_s):
    mask = time_s < SECONDS_PER_DAY
    X_train = X[mask]
    y_train = y[mask]
    X_test = X[~mask]
    y_test = y[~mask]
    return X_train, X_test, y_train, y_test


def fit_surrogate(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

def rmse(true_val, pred_val):
    return np.sqrt(np.mean((true_val - pred_val) ** 2))

def predict_physical(X, temp_supply, air_mass_flow, heat_capacitance, step):
    temp_return = X["temp_return"] 
    it_heat = X["it_heat"]
    temp_return_next = room_step(temp_return, temp_supply, step, it_heat, air_mass_flow, heat_capacitance)
    return temp_return_next

def simulate_surrogate(model, temp_start, it_heat_list, temp_outside_list):
    temps = [temp_start]
    for k in range(len(it_heat_list)):
        temp_next = model.coef_[0]*temps[-1] + model.coef_[1]*it_heat_list[k] + model.coef_[2]*temp_outside_list[k] + model.intercept_
        temps.append(temp_next)
    return temps