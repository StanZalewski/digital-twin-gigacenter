"""One look for all figures of the report: readable on paper and without colours."""
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS_DIR = Path("docs/results")  # tables in the repository, so a figure always fits the text
FIGURE_DIR = Path("docs/figures")
PAGE_WIDTH = 6.3                    # in, width of the text on A4 with 2.5 cm margins

BLACK, GREY, LIGHT = "#1a1a1a", "#8a8984", "#d9d8d3"
BLUE, ORANGE, GREEN = "#1f5fa8", "#d9601a", "#0a8f6c"  # different for colour-blind readers


def use_report_style() -> None:
    """Set fonts and lines for a figure that is printed as wide as the text."""
    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "axes.axisbelow": True, "grid.color": "0.9", "grid.linewidth": 0.6,
        "lines.linewidth": 1.4, "lines.markersize": 5, "legend.frameon": False,
        "figure.constrained_layout.use": True, "savefig.dpi": 300,
    })


def save(fig: plt.Figure, name: str) -> None:
    """Save a figure for the report."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{name}.png")
    plt.close(fig)
