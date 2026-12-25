import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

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
    RMSE = np.sqrt(np.mean((true_val - pred_val) ** 2))
    return RMSE