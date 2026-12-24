"""Plot the truth, the measurements and the Kalman filter around the load step."""
import matplotlib.pyplot as plt

from data.generate import (
    FAILURE_END_S,
    FAILURE_START_S,
    OUTPUT_DIR,
    add_sensor_faults,
    simulate_truth,
)
from estimation.kalman import run_kalman_filter
from scripts.one_rack_check import HEAT_CAPACITANCE

PLOT_START_H = 7
PLOT_END_H = 9


def kalman_check() -> None:
    """Draw the comparison and save it as a PNG file."""
    truth = simulate_truth()
    measurements = add_sensor_faults(truth)
    hours = truth["time_s"] / 3600
    exact_model = run_kalman_filter(measurements)
    wrong_model = run_kalman_filter(measurements, heat_capacitance=1.5 * HEAT_CAPACITANCE)
    estimate, margin = exact_model["temp_return_est"], 2 * exact_model["temp_return_std"]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axvspan(FAILURE_START_S / 3600, FAILURE_END_S / 3600, color="0.92", label="sensor failure")
    ax.plot(hours, measurements["temp_return_meas"], ".", color="0.6", label="measurements")
    ax.plot(hours, truth["temp_return"], color="black", linewidth=3, label="truth")
    ax.fill_between(hours, estimate - margin, estimate + margin, color="tab:orange", alpha=0.3,
                    label="filter, 95 % range")
    ax.plot(hours, estimate, color="tab:orange", label="filter")
    ax.plot(hours, wrong_model["temp_return_est"], "--", color="tab:blue", label="filter, C + 50 %")
    ax.set_xlim(PLOT_START_H, PLOT_END_H)
    ax.set_xlabel("Time [h]")
    ax.set_ylabel("Return air temp [degC]")
    ax.legend(loc="upper left")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / "kalman_check.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    kalman_check()
