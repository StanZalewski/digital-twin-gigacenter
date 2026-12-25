"""Draw the figures of chapter B, from the tables in docs/results/ and one short run."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate import FAILURE_END_S, FAILURE_START_S, add_sensor_faults, simulate_truth
from estimation.kalman import run_kalman_filter
from scripts.figure_style import (
    BLACK,
    BLUE,
    GREEN,
    GREY,
    LIGHT,
    ORANGE,
    PAGE_WIDTH,
    RESULTS_DIR,
    save,
    use_report_style,
)
from scripts.long_run import CLOGGING, SENSOR_FAULTS

HEALTHY_ERROR = 0.5  # degC, noise of the thermometer in the data contract


def plot_silent_sensor() -> None:
    """Show the filter during one hour without a thermometer, with a load step inside."""
    truth = simulate_truth(n_days=1)
    measurements = add_sensor_faults(truth)
    result = run_kalman_filter(measurements)
    hours = truth["time_s"] / 3600
    margin = 2 * result["temp_return_std"]

    fig, ax = plt.subplots(figsize=(PAGE_WIDTH, 2.7))
    ax.axvspan(FAILURE_START_S / 3600, FAILURE_END_S / 3600, color=LIGHT, alpha=0.6, linewidth=0)
    ax.text(FAILURE_START_S / 3600 + 0.02, 33.6, "no readings of the thermometer")
    ax.plot(hours, measurements["temp_return_meas"], ".", color=GREY, markersize=2.5,
            label="thermometer")
    ax.fill_between(hours, result["temp_return_est"] - margin, result["temp_return_est"] + margin,
                    color=GREEN, alpha=0.3, linewidth=0, label="estimate ± 2 std")
    ax.plot(hours, truth["temp_return"], color=BLACK, linewidth=2.2, label="truth")
    ax.plot(hours, result["temp_return_est"], "--", color=GREEN, label="estimate")
    ax.set(xlim=(7, 9), ylim=(24, 34.2), xlabel="Time", ylabel="Return air [degC]",
           title="The estimate follows the load step at 8:00 without a single reading")
    ax.set_xticks([7, 7.5, 8, 8.5, 9], ["7:00", "7:30", "8:00", "8:30", "9:00"])
    ax.legend(loc="lower right", ncols=2)
    save(fig, "silent_sensor")


def plot_false_alarms(detectors: pd.DataFrame) -> None:
    """Compare the old and the new alarm: false alarms and the time that the new one costs."""
    styles = {"median 30 min > 0.3 degC (old)": ("30 min (before)", GREY, "//"),
              "median 90 min > 0.25 degC (new)": ("90 min (now)", GREEN, "")}
    healthy = detectors[detectors["fault"] == "healthy"]
    racks = list(healthy["rack"].unique())
    faults = [name for name in detectors["fault"].unique() if name != "healthy"]
    late = detectors[(detectors["rack"] == "all three") & (detectors["fault"] != "healthy")]

    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 3.4))
    for i, (detector, (label, color, hatch)) in enumerate(styles.items()):
        shares = healthy[healthy["detector"] == detector].set_index("rack").loc[racks]
        percent = 100 * shares["false_alarms"] / shares["racks"]
        errors = np.abs(100 * shares[["low", "high"]].to_numpy().T - percent.to_numpy())
        axes[0].barh(np.arange(len(racks)) + 0.4 * i, percent, 0.36, xerr=errors, color=color,
                     hatch=hatch, edgecolor="white", label=label, error_kw={"linewidth": 0.8})
        delays = late[late["detector"] == detector].set_index("fault").loc[faults, "delay_h"]
        axes[1].plot(60 * delays, range(len(faults)), "os"[i], color=color, label=label)
    axes[0].set_yticks(np.arange(len(racks)) + 0.2, [name.replace(", ", ",\n") for name in racks])
    axes[0].set(xlabel="Healthy racks with an alarm [%]", title="False alarms, 200 racks",
                xlim=(0, 105))
    axes[1].set_yticks(range(len(faults)), faults)
    axes[1].set(xlabel="Time to the alarm [min]", title="Price: racks with all three",
                xscale="log")
    axes[1].set_xticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"])
    axes[1].minorticks_off()
    for ax in axes:
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(fig, "false_alarms")


def plot_sensitivity(table: pd.DataFrame) -> None:
    """Show for which sensors the twin is no longer better than the thermometer."""
    labels = {
        "noise of the thermometer": "Noise of the thermometer [degC]",
        "noise of all sensors": "Noise of all sensors [times the contract]",
        "time between readings": "Time between readings [s]",
        "lost readings": "Lost readings of all sensors [%]",
    }
    methods = {"thermometer": (GREY, "s-"), "mean of 5 min": (BLUE, "^-"), "twin": (GREEN, "o-")}
    rack = table[table["generator"] == "all three"]
    fig, axes = plt.subplots(2, 2, figsize=(PAGE_WIDTH, 4.4), sharey=True)
    for ax, (study, label) in zip(axes.flat, labels.items()):
        part = rack[rack["study"] == study]
        scale = {"noise of the thermometer": HEALTHY_ERROR, "lost readings": 100}.get(study, 1)
        for name, (color, style) in methods.items():
            ax.plot(scale * part["level"], part[name], style, color=color, label=name)
        ax.set(xlabel=label, yscale="log")
        if study != "lost readings":
            ax.set_xscale("log")
            ax.set_xticks(scale * part["level"], [f"{scale * level:g}" for level in part["level"]])
        ax.set_yticks([0.1, 0.2, 0.5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"])
        ax.minorticks_off()
    fig.supylabel("RMSE on a healthy day [degC]", fontsize=8.5)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, "sensitivity")


def plot_long_run(days: pd.DataFrame, versions: pd.DataFrame) -> None:
    """Show 30 days of one rack: its faults, the error and what the twin has written down."""
    fig, (top, ax) = plt.subplots(2, 1, figsize=(PAGE_WIDTH, 4.6), sharex=True,
                                  height_ratios=[1.25, 1])
    for i, (name, start_h, end_h) in enumerate([CLOGGING, *SENSOR_FAULTS]):
        for panel in (top, ax):
            panel.axvspan(start_h / 24 + 1, end_h / 24 + 1, color=LIGHT, alpha=0.7, linewidth=0)
        top.text(min(start_h / 24 + 1, 26), 4.8 - 0.7 * (i % 2), name, fontsize=7.5)
    levels = {"cannot tell": 3, "air flow": 2, "thermometer is": 1, "power meter is": 1,
              "thermometer fits": 0}
    markers = {3: ("$?$", ORANGE), 2: ("D", BLUE), 1: ("X", BLACK), 0: ("o", GREEN)}
    for row in versions.iloc[2:].itertuples():
        level = next(value for key, value in levels.items() if row.reason.startswith(key))
        marker, color = markers[level]
        top.plot(row.day, level, marker=marker, color=color, markersize=6)
    for row in versions.iloc[2:].itertuples():
        if row.reason.startswith("air flow"):
            change = row.reason.split(", ")[1].split(" ")[0].replace("-0%", "0%")
            top.annotate(change.replace("-", "−"), (row.day, 2), (0, 6),
                         textcoords="offset points", ha="center", fontsize=7.5)
    top.set_yticks([3, 2, 1, 0], ["cannot tell", "new air flow", "sensor dropped",
                                  "thermometer\nused again"])
    top.set(ylim=(-0.6, 5.3), title="What the twin has written into its version log")
    middle = days["day"] + 0.5
    ax.plot(middle, days["thermometer"], "s-", color=GREY, markersize=3.5, label="thermometer")
    ax.plot(middle, days["twin"], "o-", color=GREEN, markersize=3.5, label="twin")
    ax.set(xlabel="Day", ylabel="RMSE of the day [degC]", yscale="log", xlim=(1, 31))
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 4], ["0.1", "0.2", "0.5", "1", "2", "4"])
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.minorticks_off()
    ax.legend(loc="upper left", ncols=2)
    save(fig, "long_run")


if __name__ == "__main__":
    use_report_style()
    plot_silent_sensor()
    plot_false_alarms(pd.read_csv(RESULTS_DIR / "detectors.csv"))
    plot_sensitivity(pd.read_csv(RESULTS_DIR / "sensitivity.csv"))
    plot_long_run(pd.read_csv(RESULTS_DIR / "long_run_days.csv"),
                  pd.read_csv(RESULTS_DIR / "long_run_versions.csv"))
