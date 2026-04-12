"""Script-learning figures: family distribution, confusion matrices, one/two-step."""
from __future__ import annotations
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter
from pathlib import Path
from typing import Any
from flex_arc.visualization.helpers import FAMILY_COLORS, family_color, save_fig, set_style


def plot_script_family_distribution(script_rows: list[dict], output_dir: Path, run_id: str = "") -> Path:
    set_style()
    out = Path(output_dir) / "script_family_distribution.png"
    counts = Counter(r.get("template_type") or "unknown" for r in script_rows)
    if not counts:
        return out

    labels = sorted(counts.keys(), key=lambda k: -counts[k])
    values = [counts[k] for k in labels]
    colors = [family_color(l) for l in labels]

    fig, ax = plt.subplots(figsize=(8, max(3, len(labels) * 0.5)))
    y = range(len(labels))
    ax.barh(list(y), values, color=colors, height=0.6)
    for i, v in enumerate(values):
        ax.text(v + 0.5, i, str(v), va="center", ha="left", fontsize=9)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Count")
    title = "Script Count by Template Type"
    if run_id:
        title += f"  [{run_id}]"
    ax.set_title(title)
    return save_fig(fig, out)


def plot_one_vs_two_step(script_rows: list[dict], output_dir: Path, run_id: str = "") -> Path:
    set_style()
    out = Path(output_dir) / "one_vs_two_step.png"
    if not script_rows:
        return out

    two_step = sum(1 for r in script_rows if r.get("second_edit") is not None and r.get("second_edit") != "")
    one_step = len(script_rows) - two_step

    labels = [f"One-step (n={one_step})", f"Two-step (n={two_step})"]
    values = [one_step, two_step]
    colors = ["#4e79a7", "#f28e2b"]

    fig, ax = plt.subplots(figsize=(6, 3))
    y = range(len(labels))
    bars = ax.barh(list(y), values, color=colors, height=0.55)
    total = sum(values)
    for bar, v in zip(bars, values):
        pct = v / max(total, 1) * 100
        ax.text(v + 0.5, bar.get_y() + bar.get_height() / 2, f"{v} ({pct:.1f}%)", va="center", ha="left", fontsize=9)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Count")
    title = "One-step vs Two-step Scripts"
    if run_id:
        title += f"  [{run_id}]"
    ax.set_title(title)
    return save_fig(fig, out)


def plot_edit_confusion(
    script_rows: list[dict],
    output_dir: Path,
    edit_key: str = "first_edit",
    run_id: str = "",
) -> Path:
    set_style()
    pred_key = f"{edit_key}_pred"
    actual_key = f"{edit_key}_actual"
    has_pred = any(pred_key in r for r in script_rows)

    if has_pred:
        out = Path(output_dir) / f"{edit_key}_confusion.png"
        preds = [r.get(pred_key) or "unknown" for r in script_rows if pred_key in r or actual_key in r]
        actuals = [r.get(actual_key) or "unknown" for r in script_rows if pred_key in r or actual_key in r]
        classes = sorted(set(preds) | set(actuals))
        if not classes:
            return out
        idx = {c: i for i, c in enumerate(classes)}
        n = len(classes)
        mat = np.zeros((n, n), dtype=int)
        for p, a in zip(preds, actuals):
            mat[idx.get(a, 0), idx.get(p, 0)] += 1
        fig, ax = plt.subplots(figsize=(max(5, n * 0.8), max(4, n * 0.7)))
        im = ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(classes, fontsize=8)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, str(mat[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if mat[i, j] > mat.max() * 0.6 else "black")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        title = f"{edit_key} Confusion Matrix"
        if run_id:
            title += f"  [{run_id}]"
        ax.set_title(title)
        fig.colorbar(im, ax=ax)
        return save_fig(fig, out)
    else:
        out = Path(output_dir) / f"{edit_key}_distribution.png"
        counts = Counter(r.get(edit_key) or "unknown" for r in script_rows)
        if not counts:
            return out
        labels = sorted(counts.keys(), key=lambda k: -counts[k])
        values = [counts[k] for k in labels]
        fig, ax = plt.subplots(figsize=(8, max(3, len(labels) * 0.5)))
        y = range(len(labels))
        ax.barh(list(y), values, color="#4e79a7", height=0.6)
        for i, v in enumerate(values):
            ax.text(v + 0.5, i, str(v), va="center", ha="left", fontsize=9)
        ax.set_yticks(list(y))
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel("Count")
        title = f"{edit_key} Distribution"
        if run_id:
            title += f"  [{run_id}]"
        ax.set_title(title)
        return save_fig(fig, out)


def plot_preferred_order_confusion(script_rows: list[dict], output_dir: Path, run_id: str = "") -> Path:
    set_style()
    out = Path(output_dir) / "preferred_order_confusion.png"
    rows_with_data = [r for r in script_rows if "preferred_order_pred" in r and "preferred_order_actual" in r]
    if not rows_with_data:
        return out

    preds = [str(r.get("preferred_order_pred") or "?") for r in rows_with_data]
    actuals = [str(r.get("preferred_order_actual") or "?") for r in rows_with_data]
    classes = sorted(set(preds) | set(actuals))
    idx = {c: i for i, c in enumerate(classes)}
    n = len(classes)
    mat = np.zeros((n, n), dtype=int)
    for p, a in zip(preds, actuals):
        mat[idx.get(a, 0), idx.get(p, 0)] += 1

    fig, ax = plt.subplots(figsize=(max(4, n * 0.9), max(3, n * 0.8)))
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(classes, fontsize=9)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(mat[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if mat[i, j] > mat.max() * 0.6 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    title = "Preferred Order Confusion Matrix"
    if run_id:
        title += f"  [{run_id}]"
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    return save_fig(fig, out)


def plot_script_metrics_bars(metrics: dict, output_dir: Path, run_id: str = "") -> Path:
    set_style()
    out = Path(output_dir) / "script_metrics_bars.png"
    items = [
        ("first_edit_acc_val",   "First edit acc (val)",    "#4e79a7"),
        ("second_edit_acc_val",  "Second edit acc (val)",   "#f28e2b"),
        ("order_acc_val",        "Order acc (val)",         "#59a14f"),
        ("template_acc_val",     "Template acc (val)",      "#76b7b2"),
    ]
    labels, values, colors = [], [], []
    for key, label, color in items:
        if key in metrics:
            labels.append(label)
            values.append(float(metrics[key]))
            colors.append(color)
    if not labels:
        return out

    fig, ax = plt.subplots(figsize=(8, max(3, len(labels) * 0.6)))
    y = range(len(labels))
    bars = ax.barh(list(y), values, color=colors, height=0.6)
    for bar, v in zip(bars, values):
        ax.text(v + 0.005, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", ha="left", fontsize=9)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1.25)
    ax.invert_yaxis()
    ax.set_xlabel("Accuracy")
    title = "Script Model Validation Metrics"
    if run_id:
        title += f"  [{run_id}]"
    ax.set_title(title)
    return save_fig(fig, out)
