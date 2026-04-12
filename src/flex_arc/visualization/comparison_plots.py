"""Multi-run comparison figures."""
from __future__ import annotations
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Any
from flex_arc.visualization.helpers import FAMILY_COLORS, family_color, save_fig, set_style

_COMPARISON_METRICS = [
    ("exact_task_solve_rate",    "Exact solve rate"),
    ("exact_hypothesis_recall",  "Hypothesis recall"),
    ("final_test_accuracy",      "Test accuracy"),
    ("junk_hypothesis_rate",     "Junk rate (↓)"),
    ("average_search_steps",     "Avg search steps"),
]

_RUN_COLORS = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7"]


def plot_metric_comparison(
    runs: list[dict],
    output_dir: Path,
    run_id: str = "",
) -> Path:
    set_style()
    out = Path(output_dir) / "metric_comparison.png"
    if not runs:
        return out

    metric_keys = [k for k, _ in _COMPARISON_METRICS]
    metric_labels = [l for _, l in _COMPARISON_METRICS]
    present = [(k, l) for k, l in zip(metric_keys, metric_labels)
               if any(k in r.get("metrics", {}) for r in runs)]
    if not present:
        return out

    keys = [k for k, _ in present]
    labels = [l for _, l in present]
    n_metrics = len(keys)
    n_runs = len(runs)
    bar_h = 0.7 / n_runs
    y = np.arange(n_metrics)

    fig, ax = plt.subplots(figsize=(10, max(4, n_metrics * 0.8)))
    for i, run in enumerate(runs):
        values = [float(run.get("metrics", {}).get(k, 0)) for k in keys]
        offsets = y + (i - n_runs / 2 + 0.5) * bar_h
        color = _RUN_COLORS[i % len(_RUN_COLORS)]
        ax.barh(offsets, values, height=bar_h * 0.9, label=run.get("run_id", f"run_{i}"), color=color, alpha=0.85)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Value")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    title = "Metric Comparison Across Runs"
    if run_id:
        title += f"  [{run_id}]"
    ax.set_title(title)
    return save_fig(fig, out)


def plot_family_delta(
    runs: list[dict],
    output_dir: Path,
    baseline_idx: int = 0,
    run_id: str = "",
) -> Path:
    set_style()
    out = Path(output_dir) / "family_delta.png"
    if len(runs) < 2:
        return out

    if len(runs) == 2:
        baseline = runs[baseline_idx].get("family_solve_rates", {})
        other_idx = 1 - baseline_idx
        other = runs[other_idx].get("family_solve_rates", {})
        families = sorted(set(baseline.keys()) | set(other.keys()))
        deltas = [other.get(f, 0.0) - baseline.get(f, 0.0) for f in families]
        families_sorted = sorted(zip(families, deltas), key=lambda x: x[1])
        families = [x[0] for x in families_sorted]
        deltas = [x[1] for x in families_sorted]
        colors = ["#2ca02c" if d >= 0 else "#d62728" for d in deltas]

        fig, ax = plt.subplots(figsize=(9, max(4, len(families) * 0.45)))
        y = range(len(families))
        ax.barh(list(y), deltas, color=colors, height=0.6)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_yticks(list(y))
        ax.set_yticklabels(families)
        ax.set_xlabel(f"Δ solve rate ({runs[other_idx].get('run_id','run_1')} − {runs[baseline_idx].get('run_id','run_0')})")
        title = "Family Solve Rate Delta"
        if run_id:
            title += f"  [{run_id}]"
        ax.set_title(title)
        return save_fig(fig, out)

    # More than 2 runs: grouped bars
    all_families = sorted({f for r in runs for f in r.get("family_solve_rates", {}).keys()})
    if not all_families:
        return out

    n_fam = len(all_families)
    n_runs = len(runs)
    bar_h = 0.7 / n_runs
    y = np.arange(n_fam)

    fig, ax = plt.subplots(figsize=(10, max(4, n_fam * 0.6)))
    for i, run in enumerate(runs):
        rates = [run.get("family_solve_rates", {}).get(f, 0.0) for f in all_families]
        offsets = y + (i - n_runs / 2 + 0.5) * bar_h
        color = _RUN_COLORS[i % len(_RUN_COLORS)]
        ax.barh(offsets, rates, height=bar_h * 0.9, label=run.get("run_id", f"run_{i}"), color=color, alpha=0.85)

    ax.set_yticks(y)
    ax.set_yticklabels(all_families)
    ax.invert_yaxis()
    ax.set_xlabel("Solve rate")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    title = "Family Solve Rate by Run"
    if run_id:
        title += f"  [{run_id}]"
    ax.set_title(title)
    return save_fig(fig, out)
