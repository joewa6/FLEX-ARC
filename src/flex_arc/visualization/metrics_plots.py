"""Headline metrics, search stats, and training curve plots."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Any

from flex_arc.visualization.helpers import (
    FAMILY_COLORS, bar_colors_by_value, family_color, save_fig, set_style,
)

_HEADLINE_METRICS = [
    ("exact_task_solve_rate",          "Exact solve rate",          0.0, 1.0),
    ("exact_hypothesis_recall",        "Exact hypothesis recall",   0.0, 1.0),
    ("final_test_accuracy",            "Final test accuracy",       0.0, 1.0),
    ("mean_repair_attempts_per_task",  "Repair attempts / task",    0.0, 5.0),
    ("mean_prior_pruned_per_task",     "Prior pruned / task",       0.0, 30.0),
    ("junk_hypothesis_rate",           "Junk hypothesis rate",      0.0, 1.0),
    ("average_search_steps",           "Avg search steps",          0.0, 128.0),
    ("average_candidate_count",        "Avg candidate count",       0.0, 128.0),
]


def plot_headline_metrics(
    metrics: dict[str, Any],
    output_dir: Path,
    run_id: str = "",
) -> Path:
    set_style()
    labels, values, lo, hi = [], [], [], []
    for key, label, lo_val, hi_val in _HEADLINE_METRICS:
        if key in metrics:
            labels.append(label)
            values.append(float(metrics[key]))
            lo.append(lo_val)
            hi.append(hi_val)

    if not labels:
        return Path(output_dir) / "headline_metrics.png"

    # Normalise to [0,1] for bar length
    norm_vals = [
        (v - l) / max(h - l, 1e-6)
        for v, l, h in zip(values, lo, hi)
    ]

    fig, ax = plt.subplots(figsize=(8, max(3, len(labels) * 0.55)))
    y = range(len(labels))
    colors = ["#2ca02c" if v > 0.4 else "#ff7f0e" if v > 0.1 else "#d62728"
              for v in norm_vals]
    bars = ax.barh(list(y), norm_vals, color=colors, height=0.6)

    # Annotate with raw value
    for bar, raw in zip(bars, values):
        w = bar.get_width()
        ax.text(w + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{raw:.3f}", va="center", ha="left", fontsize=9)

    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1.25)
    ax.set_xlabel("Normalised value")
    title = "Headline Metrics"
    if run_id:
        title += f"  [{run_id}]"
    ax.set_title(title)
    ax.axvline(0.5, color="gray", linestyle="--", alpha=0.4)
    ax.invert_yaxis()

    out = Path(output_dir) / "headline_metrics.png"
    return save_fig(fig, out)


def plot_family_metrics(
    predictions_rows: list[dict[str, Any]],
    output_dir: Path,
    run_id: str = "",
) -> Path:
    set_style()
    from collections import defaultdict
    by_schema: dict[str, list] = defaultdict(list)
    for row in predictions_rows:
        schema = row.get("selected_schema") or row.get("failure_reason") or "unknown"
        by_schema[schema].append(row)

    schemas = sorted(by_schema.keys())
    solve_rates = [
        sum(r.get("task_solved", False) for r in by_schema[s]) / max(1, len(by_schema[s]))
        for s in schemas
    ]
    counts = [len(by_schema[s]) for s in schemas]
    colors = [family_color(s) for s in schemas]

    fig, axes = plt.subplots(1, 2, figsize=(12, max(3, len(schemas) * 0.5)))
    y = range(len(schemas))
    labels = [f"{s} (n={c})" for s, c in zip(schemas, counts)]

    axes[0].barh(list(y), solve_rates, color=colors, height=0.6)
    axes[0].set_yticks(list(y))
    axes[0].set_yticklabels(labels)
    axes[0].set_xlim(0, 1.05)
    axes[0].set_xlabel("Solve rate")
    axes[0].set_title("Solve Rate by Selected Schema")
    axes[0].invert_yaxis()

    avg_steps = [
        np.mean([r.get("search_steps", 0) for r in by_schema[s]])
        for s in schemas
    ]
    axes[1].barh(list(y), avg_steps, color=colors, height=0.6)
    axes[1].set_yticks(list(y))
    axes[1].set_yticklabels([])
    axes[1].set_xlabel("Avg search steps")
    axes[1].set_title("Avg Search Steps by Schema")
    axes[1].invert_yaxis()

    title = "Family / Schema Metrics"
    if run_id:
        title += f"  [{run_id}]"
    fig.suptitle(title, fontsize=12)
    out = Path(output_dir) / "family_metrics.png"
    return save_fig(fig, out)


def plot_search_histogram(
    predictions_rows: list[dict[str, Any]],
    output_dir: Path,
    run_id: str = "",
) -> Path:
    set_style()
    solved_steps   = [r.get("search_steps", 0) for r in predictions_rows if r.get("task_solved")]
    unsolved_steps = [r.get("search_steps", 0) for r in predictions_rows if not r.get("task_solved")]

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, max(max(solved_steps or [0]), max(unsolved_steps or [0])) + 1, 25)
    if unsolved_steps:
        ax.hist(unsolved_steps, bins=bins, alpha=0.6, label=f"unsolved (n={len(unsolved_steps)})",
                color="#d62728")
    if solved_steps:
        ax.hist(solved_steps, bins=bins, alpha=0.8, label=f"solved (n={len(solved_steps)})",
                color="#2ca02c")
    ax.set_xlabel("Search steps")
    ax.set_ylabel("Tasks")
    title = "Search Steps per Task"
    if run_id:
        title += f"  [{run_id}]"
    ax.set_title(title)
    ax.legend()
    out = Path(output_dir) / "search_steps_histogram.png"
    return save_fig(fig, out)


def plot_candidate_count_histogram(
    predictions_rows: list[dict[str, Any]],
    output_dir: Path,
    run_id: str = "",
) -> Path:
    set_style()
    counts = [r.get("candidate_count", 0) for r in predictions_rows]
    if not counts:
        return Path(output_dir) / "candidate_count_histogram.png"

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, max(counts) + 1, 25)
    ax.hist(counts, bins=bins, color="#4e79a7", edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Candidate count")
    ax.set_ylabel("Tasks")
    title = "Candidate Count per Task"
    if run_id:
        title += f"  [{run_id}]"
    ax.set_title(title)
    out = Path(output_dir) / "candidate_count_histogram.png"
    return save_fig(fig, out)


def plot_hypothesis_model_metrics(
    metrics: dict[str, Any],
    output_dir: Path,
    run_id: str = "",
) -> Path:
    set_style()
    items = [
        ("failure_accuracy_validation",    "Failure mode acc",      "#4e79a7"),
        ("repair_accuracy_validation",     "Repair outcome acc",    "#76b7b2"),
        ("survival_brier_validation",      "Survival Brier (↓)",    "#f28e2b"),
        ("exact_brier_validation",         "Exact Brier (↓)",       "#e15759"),
        ("mean_exact_prob_on_exact_train", "P(exact|exact rows)",   "#2ca02c"),
        ("mean_exact_prob_on_near_train",  "P(exact|near rows) (↓)","#ffbf00"),
    ]
    labels, values, colors = [], [], []
    for key, label, color in items:
        if key in metrics:
            labels.append(label)
            values.append(float(metrics[key]))
            colors.append(color)

    if not labels:
        return Path(output_dir) / "hypothesis_model_metrics.png"

    fig, ax = plt.subplots(figsize=(8, max(3, len(labels) * 0.6)))
    y = range(len(labels))
    ax.barh(list(y), values, color=colors, height=0.6)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    for i, v in enumerate(values):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", ha="left", fontsize=9)
    ax.set_xlim(0, max(values) * 1.25 + 0.05)
    ax.invert_yaxis()
    title = "Hypothesis Prior Model Metrics"
    if run_id:
        title += f"  [{run_id}]"
    ax.set_title(title)
    out = Path(output_dir) / "hypothesis_model_metrics.png"
    return save_fig(fig, out)


def plot_outcome_histogram(
    outcome_histogram: dict[str, int],
    output_dir: Path,
    title: str = "Outcome Distribution",
    filename: str = "outcome_histogram.png",
) -> Path:
    from flex_arc.visualization.helpers import OUTCOME_COLORS
    set_style()
    labels = sorted(outcome_histogram.keys(), key=lambda k: -outcome_histogram[k])
    values = [outcome_histogram[k] for k in labels]
    colors = [OUTCOME_COLORS.get(k, "#888888") for k in labels]

    fig, ax = plt.subplots(figsize=(8, max(3, len(labels) * 0.55)))
    y = range(len(labels))
    ax.barh(list(y), values, color=colors, height=0.6)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    for i, v in enumerate(values):
        ax.text(v + 0.5, i, str(v), va="center", ha="left", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Count")
    ax.set_title(title)
    out = Path(output_dir) / filename
    return save_fig(fig, out)
