"""Plot the truth, the measurements and the Kalman filter around the load step."""
import matplotlib.pyplot as plt
import pandas as pd

from data.generate import FAILURE_END_S, FAILURE_START_S, OUTPUT_DIR
from estimation.kalman import run_kalman_filter
from scripts.one_rack_check import HEAT_CAPACITANCE

PLOT_START_H = 7
PLOT_END_H = 9


def kalman_check() -> None:
    """Draw the comparison and save it as a PNG file."""
    truth = pd.read_csv(OUTPUT_DIR / "truth.csv")
    measurements = pd.read_csv(OUTPUT_DIR / "measurements.csv")
    hours = truth["time_s"] / 3600
    exact_model = run_kalman_filter(measurements)
    wrong_model = run_kalman_filter(measurements, heat_capacitance=1.5 * HEAT_CAPACITANCE)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axvspan(FAILURE_START_S / 3600, FAILURE_END_S / 3600, color="0.92", label="sensor failure")
    ax.plot(hours, measurements["temp_return_meas"], ".", color="0.6", label="measurements")
    ax.plot(hours, truth["temp_return"], color="black", linewidth=3, label="truth")
    ax.plot(hours, exact_model, color="tab:orange", label="filter")
    ax.plot(hours, wrong_model, "--", color="tab:blue", label="filter, C + 50 %")
    ax.set_xlim(PLOT_START_H, PLOT_END_H)
    ax.set_xlabel("Time [h]")
    ax.set_ylabel("Return air temp [degC]")
    ax.legend(loc="upper left")
    fig.savefig(OUTPUT_DIR / "kalman_check.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    kalman_check()