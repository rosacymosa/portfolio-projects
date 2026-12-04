"""Shared plotting style for the portfolio project reproductions.

Kept deliberately dependency-light: matplotlib only, no seaborn, so the
repository runs on a clean Python environment with four packages.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY = "#0B1220"
INK = "#2C3648"
BLUE = "#1B4DFF"
MUTED = "#6C7789"
GRID = "#E3E7EE"
GREEN = "#0E8F6E"
AMBER = "#D97706"
RED = "#B42318"


def setup():
    """Apply one consistent, restrained visual language to every figure."""
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 160,
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlecolor": NAVY,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "grid.alpha": 0.9,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {path}")
