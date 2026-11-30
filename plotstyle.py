"""Shared matplotlib style so every chart in the project looks consistent."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = {
    "navy": "#1F3A5F", "teal": "#2A9D8F", "amber": "#E9A23B", "red": "#C8553D",
    "grey": "#6B7280", "light": "#E5E7EB", "purple": "#6C5B7B", "green": "#4C9F70",
}
CYCLE = [PALETTE[k] for k in ("navy", "teal", "amber", "red", "purple", "green", "grey")]


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "figure.figsize": (8, 4.6),
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "axes.prop_cycle": matplotlib.cycler(color=CYCLE),
        "axes.titleweight": "bold", "axes.titlesize": 12, "font.size": 10,
        "legend.frameon": False,
    })


apply_style()


def save(fig, path) -> None:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
