"""Shared chart style: one validated palette, thin marks, recessive axes.

Colours come from a colourblind-validated categorical palette, used in a fixed order.
Defaulters vs non-defaulters are always the same two colours in every chart.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # render to files; no display needed
import matplotlib.pyplot as plt  # noqa: E402

from amex.config import path  # noqa: E402

# Categorical slots, in validated order (blue, orange, aqua, yellow, magenta, green, violet, red).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DIVERGING_MID = "#efefef"

TARGET_COLOR = {0: SERIES[0], 1: SERIES[1]}
TARGET_LABEL = {0: "Non-defaulter", 1: "Defaulter"}
GROUP_COLOR = {
    "Delinquency": SERIES[0],
    "Balance": SERIES[1],
    "Risk": SERIES[2],
    "Spend": SERIES[3],
    "Payment": SERIES[4],
}
SUBSAMPLE_NOTE = "Default rates are in-sample: Amex kept only 5% of non-defaulters in this data."


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "lines.linewidth": 2,
            "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
            "text.color": INK,
        }
    )


def caption(fig: plt.Figure, text: str) -> None:
    """Put a caveat on the figure itself, so it travels with the image (placed by save())."""
    fig._amex_caption = text


def _place_caption(fig: plt.Figure) -> None:
    text = getattr(fig, "_amex_caption", None)
    if not text:
        return
    fig.canvas.draw()
    bbox = fig.get_tightbbox(fig.canvas.get_renderer())  # everything drawn so far, in inches
    fig.text(bbox.x0 / fig.get_figwidth(), (bbox.y0 - 0.1) / fig.get_figheight(), text,
             ha="left", va="top", fontsize=7.5, color=INK_2)


def save(fig: plt.Figure, name: str) -> str:
    _place_caption(fig)
    out = path("figures_dir") / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out.relative_to(path("reports_dir").parent).as_posix()
