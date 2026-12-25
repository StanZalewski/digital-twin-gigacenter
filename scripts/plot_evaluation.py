"""Plot the tables of docs/results/ that come from scripts/evaluate.py."""
import matplotlib.pyplot as plt
import pandas as pd

from scripts.figure_style import (
    BLUE,
    GREEN,
    GREY,
    ORANGE,
    PAGE_WIDTH,
    RESULTS_DIR,
    save,
    use_report_style,
)

COLORS = {
    "thermometer": GREY, "Kalman filter": BLUE, "+ calibration": ORANGE,
    "+ drift detection": GREEN,
}
MARKERS = {
    "thermometer": "s", "Kalman filter": "o", "+ calibration": "^", "+ drift detection": "D",
}
X_LABEL = "RMSE [degC], log scale"


def draw_methods(ax: plt.Axes, table: pd.DataFrame, row_column: str) -> None:
    """Draw one line per row and one marker per method, with 95 % confidence intervals."""
    names = list(table[row_column].unique())
    for i, (method, color) in enumerate(COLORS.items()):
        part = table[table["method"] == method].set_index(row_column).loc[names]
        rows = [k + 0.15 * (i - 1.5) for k in range(len(names))]
        ax.errorbar(part["rmse"], rows, xerr=part["ci95"].clip(upper=0.95 * part["rmse"]),
                    fmt=MARKERS[method], color=color, linewidth=1.2, label=method)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2, 5], ["0.05", "0.1", "0.2", "0.5", "1", "2", "5"])
    ax.minorticks_off()
    ax.grid(axis="y", visible=False)
    ax.spines[["left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


def plot_healthy(summary: pd.DataFrame) -> None:
    """Compare racks that obey model A with racks that do not, no faults."""
    is_shown = (summary["scenario"] == "healthy") & (summary["block"] == "day 2")
    fig, ax = plt.subplots(figsize=(PAGE_WIDTH, 3.2))
    draw_methods(ax, summary[is_shown], "generator")
    ax.set_xlabel(X_LABEL)
    ax.set_title("Healthy rack, day 2: what the twin loses when the rack is not model A")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
    save(fig, "evaluation_healthy")


def plot_faults(summary: pd.DataFrame) -> None:
    """Compare the methods after every fault, for both kinds of racks."""
    after = summary[summary["block"] == "day 3 after the fault"]
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 5.2), sharex=True, sharey=True)
    titles = {"same model": "The rack is model A", "all three": "The rack is not model A"}
    for ax, (generator, title) in zip(axes, titles.items()):
        draw_methods(ax, after[after["generator"] == generator], "scenario")
        ax.set_title(title)
        ax.set_xlabel(X_LABEL)
    axes[0].invert_yaxis()  # shared axis: both panels have turned it
    fig.suptitle("Day 3, from the fault to midnight (synthetic data)",
                 x=0.01, ha="left", fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4,
               frameon=False)
    save(fig, "evaluation_faults")


if __name__ == "__main__":
    use_report_style()
    summary_table = pd.read_csv(RESULTS_DIR / "summary.csv")
    plot_healthy(summary_table)
    plot_faults(summary_table)
