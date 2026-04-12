"""Teacher novelty and source mix diagnostics."""
from __future__ import annotations
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from flex_arc.visualization.helpers import FAMILY_COLORS, OUTCOME_COLORS, family_color, save_fig, set_style


def plot_teacher_source_mix(source_mix_rows: list[dict], output_dir: Path, run_id: str = "") -> Path:
    set_style()
    out = Path(output_dir) / "teacher_source_mix.png"
    counts = Counter()
    for r in source_mix_rows:
        counts[r.get("source") or "unknown"] += int(r.get("count", 1))
    if not counts:
        return out

    labels = sorted(counts.keys(), key=lambda k: -counts[k])
    values = [counts[k] for k in labels]
    colors = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1"]

    fig, ax = plt.subplots(figsize=(8, max(3, len(labels) * 0.5)))
    y = range(len(labels))
    bars = ax.barh(list(y), values, color=[colors[i % len(colors)] for i in range(len(labels))], height=0.6)
    for bar, v in zip(bars, values):
        ax.text(v + 0.5, bar.get_y() + bar.get_height() / 2, str(v), va="center", ha="left", fontsize=9)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Count")
    title = "Teacher Candidate Source Mix"
    if run_id:
        title += f"  [{run_id}]"
    ax.set_title(title)
    return save_fig(fig, out)


def plot_novelty_histogram(novelty_rows: list[dict], output_dir: Path, run_id: str = "") -> Path:
    set_style()
    out = Path(output_dir) / "teacher_novelty_histogram.png"
    novel = [float(r.get("novelty_score", 0)) for r in novelty_rows if r.get("is_novel")]
    non_novel = [float(r.get("novelty_score", 0)) for r in novelty_rows if not r.get("is_novel")]
    if not novel and not non_novel:
        return out

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 31)
    if non_novel:
        ax.hist(non_novel, bins=bins, alpha=0.6, label=f"non-novel (n={len(non_novel)})", color="#aaaaaa")
    if novel:
        ax.hist(novel, bins=bins, alpha=0.8, label=f"novel (n={len(novel)})", color="#4e79a7")
    ax.set_xlabel("Novelty score")
    ax.set_ylabel("Count")
    ax.legend()
    title = "Teacher Candidate Novelty Score"
    if run_id:
        title += f"  [{run_id}]"
    ax.set_title(title)
    return save_fig(fig, out)


def plot_teacher_family_mix(family_mix_rows: list[dict], output_dir: Path, run_id: str = "") -> Path:
    set_style()
    out = Path(output_dir) / "teacher_family_mix.png"
    by_source: dict[str, Counter] = defaultdict(Counter)
    for r in family_mix_rows:
        src = r.get("source") or "unknown"
        fam = r.get("family") or "unknown"
        by_source[src][fam] += int(r.get("count", 1))

    sources = sorted(by_source.keys(), key=lambda s: -sum(by_source[s].values()))
    if not sources:
        return out

    all_families = sorted({f for s in sources for f in by_source[s].keys()},
                          key=lambda f: -sum(by_source[s].get(f, 0) for s in sources))

    fig, ax = plt.subplots(figsize=(10, max(3, len(sources) * 0.6)))
    bar_h = 0.65
    y = np.arange(len(sources))
    bottoms = np.zeros(len(sources))

    for fam in all_families:
        vals = [by_source[s].get(fam, 0) for s in sources]
        color = FAMILY_COLORS.get(fam, "#888888")
        ax.barh(y, vals, left=bottoms, height=bar_h, label=fam, color=color, alpha=0.85)
        bottoms += np.array(vals, dtype=float)

    ax.set_yticks(y)
    ax.set_yticklabels(sources)
    ax.invert_yaxis()
    ax.set_xlabel("Count")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    title = "Teacher Candidate Family Mix by Source"
    if run_id:
        title += f"  [{run_id}]"
    ax.set_title(title)
    return save_fig(fig, out)


def plot_harvest_outcome_breakdown(harvest_rows: list[dict], output_dir: Path, run_id: str = "") -> Path:
    set_style()
    out = Path(output_dir) / "harvest_outcome_breakdown.png"
    counts = Counter(r.get("outcome") or "unknown" for r in harvest_rows)
    if not counts:
        return out

    labels = sorted(counts.keys(), key=lambda k: -counts[k])
    values = [counts[k] for k in labels]
    colors = [OUTCOME_COLORS.get(k, "#888888") for k in labels]

    fig, ax = plt.subplots(figsize=(8, max(3, len(labels) * 0.5)))
    y = range(len(labels))
    ax.barh(list(y), values, color=colors, height=0.6)
    for i, v in enumerate(values):
        ax.text(v + 0.5, i, str(v), va="center", ha="left", fontsize=9)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Count")
    title = "Harvest Outcome Breakdown"
    if run_id:
        title += f"  [{run_id}]"
    ax.set_title(title)
    return save_fig(fig, out)


def plot_teacher_exact_by_source(source_mix_rows: list[dict], output_dir: Path, run_id: str = "") -> Path:
    set_style()
    out = Path(output_dir) / "teacher_exact_by_source.png"
    rows = [r for r in source_mix_rows if "exact_rate" in r]
    if not rows:
        return out

    rows_sorted = sorted(rows, key=lambda r: -float(r.get("exact_rate", 0)))
    labels = [f"{r.get('source','?')} (n={r.get('total','?')})" for r in rows_sorted]
    values = [float(r.get("exact_rate", 0)) for r in rows_sorted]
    colors = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f"]

    fig, ax = plt.subplots(figsize=(8, max(3, len(labels) * 0.5)))
    y = range(len(labels))
    bars = ax.barh(list(y), values, color=[colors[i % len(colors)] for i in range(len(labels))], height=0.6)
    for bar, v in zip(bars, values):
        ax.text(v + 0.005, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", ha="left", fontsize=9)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1.2)
    ax.set_xlabel("Exact consistency rate")
    ax.invert_yaxis()
    title = "Exact Consistency Rate by Source"
    if run_id:
        title += f"  [{run_id}]"
    ax.set_title(title)
    return save_fig(fig, out)
