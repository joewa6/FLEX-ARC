"""ARC task grid panel rendering."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Any

from flex_arc.visualization.helpers import ARC_COLORS, arc_cmap, save_fig, set_style

Grid = list[list[int]]


def render_grid(
    ax: Any,
    grid: Grid,
    title: str = "",
    border_color: str = "#333333",
    border_width: float = 1.5,
) -> None:
    """Render a single ARC grid on axes using the standard 10-color palette."""
    if not grid:
        ax.text(0.5, 0.5, "(empty)", ha="center", va="center", transform=ax.transAxes)
        ax.set_visible(False)
        return

    arr = np.array(grid, dtype=float)
    cmap = arc_cmap()
    ax.imshow(arr, cmap=cmap, vmin=0, vmax=9, interpolation="nearest", aspect="equal")

    h, w = arr.shape
    # Draw grid lines
    for x in range(w + 1):
        ax.axvline(x - 0.5, color="#555555", linewidth=0.4, alpha=0.6)
    for y in range(h + 1):
        ax.axhline(y - 0.5, color="#555555", linewidth=0.4, alpha=0.6)

    # Border
    for spine in ax.spines.values():
        spine.set_edgecolor(border_color)
        spine.set_linewidth(border_width)

    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9, pad=3)


def _cell_size(grid: Grid, max_px: int = 120) -> float:
    if not grid:
        return 1.0
    h, w = len(grid), len(grid[0])
    return min(max_px / max(h, w, 1), 30) / 10.0


def plot_task_panel(
    task_id: str,
    train_inputs: list[Grid],
    train_outputs: list[Grid],
    test_inputs: list[Grid],
    predictions: list[Grid] | None = None,
    expected_outputs: list[Grid] | None = None,
    run_id: str = "",
    solved: bool | None = None,
) -> plt.Figure:
    """
    Compact panel for one ARC task.
    Row layout: each train pair is (input | output), then test (input | pred | expected).
    """
    set_style()
    n_train = min(len(train_inputs), 6)
    n_test = len(test_inputs)
    # cols: input + output for each train pair; then test cols
    test_cols = 1 + int(predictions is not None) + int(expected_outputs is not None)
    total_cols = 2 * n_train + test_cols

    fig_w = max(total_cols * 1.4, 5)
    fig_h = 2.5
    fig, axes = plt.subplots(1, total_cols, figsize=(fig_w, fig_h))
    if total_cols == 1:
        axes = [axes]

    col = 0
    for i in range(n_train):
        render_grid(axes[col], train_inputs[i], title=f"T{i+1} in")
        col += 1
        render_grid(axes[col], train_outputs[i], title=f"T{i+1} out")
        col += 1

    for i in range(min(n_test, 1)):
        render_grid(axes[col], test_inputs[i], title="test in", border_color="#1a6faf")
        col += 1
        if predictions is not None and i < len(predictions):
            render_grid(axes[col], predictions[i], title="prediction",
                        border_color="#2ca02c" if solved else "#d62728")
            col += 1
        if expected_outputs is not None and i < len(expected_outputs):
            render_grid(axes[col], expected_outputs[i], title="expected", border_color="#888888")
            col += 1

    # Hide unused axes
    while col < total_cols:
        axes[col].set_visible(False)
        col += 1

    badge = ""
    if solved is True:
        badge = " ✓ SOLVED"
    elif solved is False:
        badge = " ✗ FAILED"
    title = f"{task_id}{badge}"
    if run_id:
        title += f"  [{run_id}]"
    fig.suptitle(title, fontsize=11, y=1.02)
    return fig


def plot_task_from_predictions_row(
    row: dict[str, Any],
    output_dir: Path,
    task_data: dict[str, Any] | None = None,
) -> Path | None:
    """
    Plot task panel from a predictions.jsonl row.
    ``row["predictions"]`` contains [{prediction: Grid, expected: Grid, exact: bool}].
    ``task_data`` optionally provides {"train_inputs": ..., "train_outputs": ...}.
    """
    task_id = row.get("task_id", "unknown")
    preds_list = row.get("predictions", [])
    if not preds_list:
        return None

    preds  = [p["prediction"] for p in preds_list if "prediction" in p]
    expctd = [p.get("expected") for p in preds_list if p.get("expected")]

    train_inputs  = task_data["train_inputs"]  if task_data else []
    train_outputs = task_data["train_outputs"] if task_data else []
    test_inputs   = task_data["test_inputs"]   if task_data else (preds[:1] if not preds else [])

    fig = plot_task_panel(
        task_id=task_id,
        train_inputs=train_inputs,
        train_outputs=train_outputs,
        test_inputs=test_inputs,
        predictions=preds or None,
        expected_outputs=expctd or None,
        solved=row.get("task_solved"),
    )
    out = Path(output_dir) / f"{task_id}.png"
    return save_fig(fig, out)


def plot_grid_gallery(
    rows: list[dict[str, Any]],
    output_dir: Path,
    max_tasks: int = 20,
    label: str = "tasks",
) -> Path:
    """
    Multi-task gallery: one row per task showing best prediction grid only.
    Used for quick overview of solved/unsolved tasks.
    """
    set_style()
    rows = rows[:max_tasks]
    if not rows:
        return Path(output_dir) / f"{label}_gallery.png"

    ncols = min(5, len(rows))
    nrows = (len(rows) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2, nrows * 2.2))
    axes_flat = np.array(axes).flatten() if nrows * ncols > 1 else [axes]

    for i, (ax, row) in enumerate(zip(axes_flat, rows)):
        preds_list = row.get("predictions", [])
        grid = preds_list[0]["prediction"] if preds_list else []
        solved = row.get("task_solved", False)
        border = "#2ca02c" if solved else "#d62728"
        tid = row.get("task_id", "?")[:10]
        render_grid(ax, grid, title=tid, border_color=border)

    for ax in axes_flat[len(rows):]:
        ax.set_visible(False)

    status = f"{sum(r.get('task_solved', False) for r in rows)}/{len(rows)} solved"
    fig.suptitle(f"{label}  ({status})", fontsize=11)
    out = Path(output_dir) / f"{label}_gallery.png"
    return save_fig(fig, out)
