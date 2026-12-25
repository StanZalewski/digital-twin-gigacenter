import pandas as pd

from model.surrogate import make_dataset, split_by_time, fit_surrogate, rmse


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


if __name__ == "__main__":
    surrogate_check()