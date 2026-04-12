"""Falsification and prior usage diagnostics."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from flex_arc.visualization.helpers import (
    FAILURE_COLORS, FAMILY_COLORS, family_color, save_fig, set_style,
)


def plot_failure_histogram(
    search_rows: list[dict[str, Any]],
    output_dir: Path,
    run_id: str = "",
) -> Path:
    set_style()
    failures = [r.get("dominant_failure") or "unknown" for r in search_rows]
    counts = Counter(failures)
    labels = sorted(counts.keys(), key=lambda k: -counts[k])[:16]
    values = [counts[k] for k in labels]
    colors = [FAILURE_COLORS.get(k, "#888888") for k in labels]

    fig, ax = plt.subplots(figsize=(8, max(3, len(labels) * 0.55)))
    y = range(len(labels))
    ax.barh(list(y), values, color=colors, height=0.65)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    for i, v in enumerate(values):
        ax.text(v + 1, i, str(v), va="center", ha="left", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Candidates")
    title = "Failure Type Distribution"
    if run_id:
        title += f"  [{run_id}]"
    ax.set_title(title)
    out = Path(output_dir) / "failure_type_histogram.png"
    return save_fig(fig, out)


def plot_consistency_histogram(
    search_rows: list[dict[str, Any]],
    output_dir: Path,
    run_id: str = "",
) -> Path:
    set_style()
    exact  = [r.get("mean_pair_consistency", 0) for r in search_rows
              if float(r.get("exact_train_consistency", 0)) >= 1.0]
    near   = [r.get("mean_pair_consistency", 0) for r in search_rows
              if 0 < float(r.get("exact_train_consistency", 0)) < 1.0
              or (float(r.get("mean_pair_consistency", 0)) >= 0.5
                  and float(r.get("exact_train_consistency", 0)) == 0)]
    junk   = [r.get("mean_pair_consistency", 0) for r in search_rows
              if float(r.get("mean_pair_consistency", 0)) < 0.3]

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 31)
    if junk:
        ax.hist(junk,  bins=bins, alpha=0.5, label=f"junk (n={len(junk)})",  color="#d62728", density=True)
    if near:
        ax.hist(near,  bins=bins, alpha=0.6, label=f"near (n={len(near)})",  color="#ffbf00", density=True)
    if exact:
        ax.hist(exact, bins=bins, alpha=0.8, label=f"exact (n={len(exact)})", color="#2ca02c", density=True)
    ax.set_xlabel("Mean pair consistency")
    ax.set_ylabel("Density")
    ax.legend()
    title = "Consistency Distribution"
    if run_id:
        title += f"  [{run_id}]"
    ax.set_title(title)
    out = Path(output_dir) / "consistency_histogram.png"
    return save_fig(fig, out)


def plot_sharedness_histogram(
    search_rows: list[dict[str, Any]],
    output_dir: Path,
    run_id: str = "",
) -> Path:
    set_style()
    scores = [float(r.get("cross_example_sharedness_score", 0)) for r in search_rows]
    if not scores:
        return Path(output_dir) / "sharedness_histogram.png"

    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(0, 1, 21)
    ax.hist(scores, bins=bins, color="#4e79a7", edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Cross-example sharedness score")
    ax.set_ylabel("Candidates")
    title = "Sharedness Distribution"
    if run_id:
        title += f"  [{run_id}]"
    ax.set_title(title)
    ax.axvline(np.mean(scores), color="#d62728", linestyle="--", label=f"mean={np.mean(scores):.2f}")
    ax.legend()
    out = Path(output_dir) / "sharedness_histogram.png"
    return save_fig(fig, out)


def plot_failure_by_family(
    search_rows: list[dict[str, Any]],
    output_dir: Path,
    run_id: str = "",
) -> Path:
    set_style()
    # Build family → failure_mode → count
    family_failures: dict[str, Counter] = defaultdict(Counter)
    for r in search_rows:
        fam = r.get("template_type") or "unknown"
        fail = r.get("dominant_failure") or "unknown"
        family_failures[fam][fail] += 1

    families = sorted(family_failures.keys(), key=lambda f: -sum(family_failures[f].values()))[:12]
    if not families:
        return Path(output_dir) / "failure_by_family.png"

    all_modes = sorted({m for fam in families for m in family_failures[fam].keys()},
                       key=lambda m: -sum(family_failures[f].get(m, 0) for f in families))[:8]

    fig, ax = plt.subplots(figsize=(10, max(4, len(families) * 0.6)))
    bar_h = 0.65
    bottoms = np.zeros(len(families))
    y = np.arange(len(families))

    for mode in all_modes:
        vals = [family_failures[fam].get(mode, 0) for fam in families]
        color = FAILURE_COLORS.get(mode, "#888888")
        ax.barh(y, vals, left=bottoms, height=bar_h, label=mode, color=color, alpha=0.85)
        bottoms += np.array(vals, dtype=float)

    ax.set_yticks(y)
    ax.set_yticklabels(families)
    ax.invert_yaxis()
    ax.set_xlabel("Candidates")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    title = "Failure Mode by Template Type"
    if run_id:
        title += f"  [{run_id}]"
    ax.set_title(title)
    out = Path(output_dir) / "failure_by_family.png"
    return save_fig(fig, out)


def plot_prior_score_distribution(
    prior_usage_rows: list[dict[str, Any]],
    output_dir: Path,
    run_id: str = "",
) -> Path:
    set_style()
    pruned = [float(r.get("prior_score", 0)) for r in prior_usage_rows if r.get("pruned")]
    kept   = [float(r.get("prior_score", 0)) for r in prior_usage_rows if not r.get("pruned")]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    bins = np.linspace(0, 1, 26)

    if kept:
        axes[0].hist(kept,   bins=bins, alpha=0.6, label=f"kept (n={len(kept)})",    color="#2ca02c", density=True)
    if pruned:
        axes[0].hist(pruned, bins=bins, alpha=0.6, label=f"pruned (n={len(pruned)})", color="#d62728", density=True)
    axes[0].set_xlabel("Prior score")
    axes[0].set_ylabel("Density")
    axes[0].legend()
    axes[0].set_title("Prior Score: Pruned vs Kept")

    exact_p  = [float(r.get("exact_probability", 0))    for r in prior_usage_rows]
    surv_p   = [float(r.get("survival_probability", 0)) for r in prior_usage_rows]
    bins2 = np.linspace(0, 1, 26)
    axes[1].hist(surv_p,  bins=bins2, alpha=0.6, label="survival prob", color="#4e79a7", density=True)
    axes[1].hist(exact_p, bins=bins2, alpha=0.6, label="exact prob",    color="#59a14f", density=True)
    axes[1].set_xlabel("Probability")
    axes[1].set_ylabel("Density")
    axes[1].legend()
    axes[1].set_title("Prior Head Probabilities")

    title = "Prior Score Distribution"
    if run_id:
        title += f"  [{run_id}]"
    fig.suptitle(title, fontsize=12)
    out = Path(output_dir) / "prior_score_distribution.png"
    return save_fig(fig, out)
