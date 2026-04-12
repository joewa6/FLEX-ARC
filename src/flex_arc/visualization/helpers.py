"""Shared helpers: ARC color palette, figure style, save utilities."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Any

# ── ARC 10-color palette ────────────────────────────────────────────
ARC_COLORS: dict[int, tuple[float, float, float]] = {
    0: (0.0,          0.0,          0.0),           # black
    1: (0.0,          0.0,          0.659),          # blue
    2: (0.988,        0.0,          0.0),            # red
    3: (0.0,          0.659,        0.0),            # green
    4: (0.988,        0.988,        0.0),            # yellow
    5: (0.329,        0.329,        0.329),          # grey
    6: (0.659,        0.0,          0.988),          # fuchsia
    7: (0.988,        0.329,        0.0),            # orange
    8: (0.0,          0.659,        0.988),          # azure
    9: (0.329,        0.0,          0.0),            # maroon
}

# Deterministic family color mapping
_FAM_PALETTE = [
    "#4e79a7", "#f28e2b", "#e15759", "#76b7b2",
    "#59a14f", "#edc948", "#b07aa1", "#ff9da7",
    "#9c755f", "#bab0ac",
]
_KNOWN_FAMILIES = [
    "crop_like", "recolor_like", "tile_like", "reflect_rotate_like",
    "constant_fill_like", "translate_like", "delete_or_isolate_like",
    "compose", "crop", "recolor", "tile", "translate", "delete",
    "crop_recolor", "recolor_crop", "tile_recolor", "other",
]
FAMILY_COLORS: dict[str, str] = {
    fam: _FAM_PALETTE[i % len(_FAM_PALETTE)]
    for i, fam in enumerate(_KNOWN_FAMILIES)
}

OUTCOME_COLORS = {
    "exact_consistent":          "#2ca02c",
    "near_consistent":           "#ffbf00",
    "near_color":                "#ffe066",
    "near_local":                "#ffd966",
    "near_repairable":           "#ffc966",
    "inconsistent_transform":    "#d62728",
    "inconsistent_output_shape": "#e06666",
    "inconsistent_binding":      "#ff7f0e",
    "inconsistent_composition":  "#c5b0d5",
    "junk":                      "#aaaaaa",
    "other":                     "#888888",
}

FAILURE_COLORS = {
    "wrong_parameter":            "#e15759",
    "color_mismatch":             "#f28e2b",
    "partial_local_match":        "#edc948",
    "composition_order_failure":  "#76b7b2",
    "shape_mismatch":             "#b07aa1",
    "near_consistent":            "#ffbf00",
    "other":                      "#aaaaaa",
}


def set_style() -> None:
    plt.rcParams.update({
        "font.size":         10,
        "axes.titlesize":    12,
        "axes.labelsize":    10,
        "xtick.labelsize":   9,
        "ytick.labelsize":   9,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.grid":         True,
        "grid.alpha":        0.3,
        "grid.linestyle":    "--",
        "figure.dpi":        130,
    })


def save_fig(fig: Any, path: Path | str, dpi: int = 130) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def arc_cmap() -> matplotlib.colors.ListedColormap:
    colors = [ARC_COLORS[i] for i in range(10)]
    return matplotlib.colors.ListedColormap(colors)


def family_color(family: str) -> str:
    return FAMILY_COLORS.get(family, FAMILY_COLORS["other"])


def bar_colors_by_value(
    values: list[float],
    low_thresh: float = 0.1,
    high_thresh: float = 0.5,
) -> list[str]:
    """Green if high, orange if medium, red if low."""
    out = []
    for v in values:
        if v >= high_thresh:
            out.append("#2ca02c")
        elif v >= low_thresh:
            out.append("#ff7f0e")
        else:
            out.append("#d62728")
    return out
