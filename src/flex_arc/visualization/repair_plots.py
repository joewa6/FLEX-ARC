"""Repair diagnostics: attempt rates, success rates, score deltas."""
from __future__ import annotations
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
from pathlib import Path
from typing import Any
from flex_arc.visualization.helpers import FAMILY_COLORS, family_color, save_fig, set_style


def plot_repair_overview(repair_rows: list[dict], output_dir: Path, run_id: str = "") -> Path:
    set_style()
    out = Path(output_dir) / "repair_overview.png"
    if not repair_rows:
        return out
    attempt_rate = np.mean([bool(r.get("attempted")) for r in repair_rows])
    attempted = [r for r in repair_rows if r.get("attempted")]
    success_rate = np.mean([bool(r.get("success")) for r in attempted]) if attempted else 0.0
    near_exact_rate = np.mean([bool(r.get("near_to_exact")) for r in attempted]) if attempted else 0.0

    labels = ["Attempt rate", "Success rate (|attempted)", "Near→Exact rate (|attempted)"]
    values = [attempt_rate, success_rate, near_exact_rate]
    colors = ["#4e79a7", "#2ca02c", "#59a14f"]

    fig, ax = plt.subplots(figsize=(7, 3))
    y = range(len(labels))
    bars = ax.barh(list(y), values, color=colors, height=0.55)
    for bar, v in zip(bars, values):
        ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", ha="left", fontsize=9)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1.25)
    ax.set_xlabel("Rate")
    title = "Repair Overview"
    if run_id:
        title += f"  [{run_id}]"
    ax.set_title(title)
    ax.invert_yaxis()
    return save_fig(fig, out)


def plot_repair_delta_histogram(repair_rows: list[dict], output_dir: Path, run_id: str = "") -> Path:
    set_style()
    out = Path(output_dir) / "repair_delta_histogram.png"
    deltas = []
    for r in repair_rows:
        before = r.get("consistency_before")
        after = r.get("consistency_after")
        if before is not None and after is not None:
            deltas.append(float(after) - float(before))
    if not deltas:
        return out

    pos = [d for d in deltas if d >= 0]
    neg = [d for d in deltas if d < 0]

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(-1, 1, 41)
    if neg:
        ax.hist(neg, bins=bins, alpha=0.7, label=f"negative delta (n={len(neg)})", color="#d62728")
    if pos:
        ax.hist(pos, bins=bins, alpha=0.7, label=f"positive delta (n={len(pos)})", color="#2ca02c")
    ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Consistency delta (after − before)")
    ax.set_ylabel("Count")
    ax.legend()
    title = "Repair Consistency Delta"
    if run_id:
        title += f"  [{run_id}]"
    ax.set_title(title)
    return save_fig(fig, out)


def plot_repair_rate_by_family(repair_rows: list[dict], output_dir: Path, run_id: str = "") -> Path:
    set_style()
    out = Path(output_dir) / "repair_success_by_family.png"
    by_fam: dict[str, list] = defaultdict(list)
    for r in repair_rows:
        fam = r.get("template_type") or "unknown"
        by_fam[fam].append(r)

    families = sorted(by_fam.keys(), key=lambda f: -np.mean([bool(r.get("success")) for r in by_fam[f]]))
    if not families:
        return out

    rates = [np.mean([bool(r.get("success")) for r in by_fam[f]]) for f in families]
    colors = [family_color(f) for f in families]

    fig, ax = plt.subplots(figsize=(8, max(3, len(families) * 0.5)))
    y = range(len(families))
    bars = ax.barh(list(y), rates, color=colors, height=0.6)
    for bar, v in zip(bars, rates):
        ax.text(v + 0.005, bar.get_y() + bar.get_height() / 2, f"{v:.2f}", va="center", ha="left", fontsize=9)
    ax.set_yticks(list(y))
    ax.set_yticklabels([f"{f} (n={len(by_fam[f])})" for f in families])
    ax.set_xlim(0, 1.2)
    ax.set_xlabel("Success rate")
    ax.invert_yaxis()
    title = "Repair Success Rate by Family"
    if run_id:
        title += f"  [{run_id}]"
    ax.set_title(title)
    return save_fig(fig, out)


def plot_repair_type_histogram(repair_rows: list[dict], output_dir: Path, run_id: str = "") -> Path:
    set_style()
    out = Path(output_dir) / "repair_type_histogram.png"
    from collections import Counter
    counts = Counter(r.get("repair_type") or "unknown" for r in repair_rows)
    if not counts:
        return out

    labels = sorted(counts.keys(), key=lambda k: -counts[k])
    values = [counts[k] for k in labels]

    fig, ax = plt.subplots(figsize=(8, max(3, len(labels) * 0.5)))
    y = range(len(labels))
    ax.barh(list(y), values, color="#76b7b2", height=0.6)
    for i, v in enumerate(values):
        ax.text(v + 0.5, i, str(v), va="center", ha="left", fontsize=9)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Count")
    title = "Repair Type Distribution"
    if run_id:
        title += f"  [{run_id}]"
    ax.set_title(title)
    return save_fig(fig, out)
