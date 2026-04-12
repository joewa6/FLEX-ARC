"""Single-run report generation."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import json

from flex_arc.reporting.loaders import RunArtifacts, load_run
from flex_arc.visualization.metrics_plots import (
    plot_headline_metrics, plot_family_metrics, plot_search_histogram,
    plot_candidate_count_histogram, plot_hypothesis_model_metrics, plot_outcome_histogram,
)
from flex_arc.visualization.falsification_plots import (
    plot_failure_histogram, plot_consistency_histogram, plot_sharedness_histogram,
    plot_failure_by_family, plot_prior_score_distribution,
)
from flex_arc.visualization.repair_plots import (
    plot_repair_overview, plot_repair_delta_histogram, plot_repair_rate_by_family, plot_repair_type_histogram,
)
from flex_arc.visualization.teacher_plots import (
    plot_teacher_source_mix, plot_novelty_histogram, plot_teacher_family_mix,
    plot_harvest_outcome_breakdown,
)
from flex_arc.visualization.task_grids import plot_grid_gallery


def generate_run_report(run_dir: Path, output_dir: Path | None = None) -> Path:
    art = load_run(run_dir)
    if output_dir is None:
        output_dir = Path("outputs/reports") / art.run_id
    figs_dir = output_dir / "figures"
    for sub in ["metrics", "falsification", "repair", "teacher", "task_examples"]:
        (figs_dir / sub).mkdir(parents=True, exist_ok=True)

    generated = []

    if art.metrics:
        p = plot_headline_metrics(art.metrics, figs_dir / "metrics", run_id=art.run_id)
        generated.append(p)
    if art.predictions:
        for fn in [plot_family_metrics, plot_search_histogram, plot_candidate_count_histogram]:
            try:
                p = fn(art.predictions, figs_dir / "metrics", run_id=art.run_id)
                generated.append(p)
            except Exception:
                pass
    if art.metrics:
        try:
            p = plot_hypothesis_model_metrics(art.metrics, figs_dir / "metrics", run_id=art.run_id)
            generated.append(p)
        except Exception:
            pass

    if art.search_rows:
        for fn in [plot_failure_histogram, plot_consistency_histogram, plot_sharedness_histogram, plot_failure_by_family]:
            try:
                p = fn(art.search_rows, figs_dir / "falsification", run_id=art.run_id)
                generated.append(p)
            except Exception:
                pass
    if art.prior_usage:
        try:
            p = plot_prior_score_distribution(art.prior_usage, figs_dir / "falsification", run_id=art.run_id)
            generated.append(p)
        except Exception:
            pass

    if art.repair_rows:
        for fn in [plot_repair_overview, plot_repair_delta_histogram, plot_repair_rate_by_family, plot_repair_type_histogram]:
            try:
                p = fn(art.repair_rows, figs_dir / "repair", run_id=art.run_id)
                generated.append(p)
            except Exception:
                pass

    if art.source_mix:
        try:
            p = plot_teacher_source_mix(art.source_mix, figs_dir / "teacher", run_id=art.run_id)
            generated.append(p)
        except Exception:
            pass
    if art.novelty_rows:
        try:
            p = plot_novelty_histogram(art.novelty_rows, figs_dir / "teacher", run_id=art.run_id)
            generated.append(p)
        except Exception:
            pass
    if art.teacher_candidates:
        try:
            p = plot_harvest_outcome_breakdown(art.teacher_candidates, figs_dir / "teacher", run_id=art.run_id)
            generated.append(p)
        except Exception:
            pass

    if art.predictions:
        solved = [r for r in art.predictions if r.get("task_solved")]
        unsolved = [r for r in art.predictions if not r.get("task_solved")]
        try:
            plot_grid_gallery(solved[:20], figs_dir / "task_examples", label="solved")
            plot_grid_gallery(unsolved[:20], figs_dir / "task_examples", label="unsolved")
        except Exception:
            pass

    _write_summary_md(art, generated, output_dir)
    return output_dir


def _write_summary_md(art: RunArtifacts, generated: list[Path], output_dir: Path) -> None:
    m = art.metrics
    lines = [
        f"# FELIX Run Report: {art.run_id}",
        "",
        "## Headline Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
    ]
    for key, label in [
        ("exact_task_solve_rate",        "Exact solve rate"),
        ("exact_hypothesis_recall",      "Exact hypothesis recall"),
        ("final_test_accuracy",          "Final test accuracy"),
        ("junk_hypothesis_rate",         "Junk hypothesis rate"),
        ("average_search_steps",         "Avg search steps"),
        ("mean_repair_attempts_per_task","Repair attempts / task"),
        ("mean_prior_pruned_per_task",   "Prior pruned / task"),
    ]:
        if key in m:
            lines.append(f"| {label} | {float(m[key]):.4f} |")
    lines += ["", "## Figures", ""]
    for p in generated:
        rel = p.relative_to(output_dir) if p.is_relative_to(output_dir) else p
        lines.append(f"- [{p.name}]({rel})")
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n")
