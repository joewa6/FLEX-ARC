"""Multi-run comparison report generation."""
from __future__ import annotations
from pathlib import Path

from flex_arc.reporting.loaders import load_run
from flex_arc.visualization.comparison_plots import plot_metric_comparison, plot_family_delta


def generate_comparison_report(run_dirs: list[Path], output_dir: Path | None = None, name: str = "comparison") -> Path:
    arts = [load_run(d) for d in run_dirs]
    if output_dir is None:
        output_dir = Path("outputs/reports") / name
    figs_dir = output_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    run_dicts = [{"run_id": a.run_id, "metrics": a.metrics} for a in arts]
    generated = []
    try:
        p = plot_metric_comparison(run_dicts, figs_dir)
        generated.append(p)
    except Exception:
        pass

    if len(arts) == 2:
        def _family_solve_rates(predictions):
            from collections import defaultdict
            by_fam = defaultdict(list)
            for r in predictions:
                fam = r.get("template_type") or r.get("selected_schema") or "unknown"
                by_fam[fam].append(r.get("task_solved", False))
            return {f: sum(v) / max(1, len(v)) for f, v in by_fam.items()}

        run_dicts2 = [
            {"run_id": a.run_id, "family_solve_rates": _family_solve_rates(a.predictions)}
            for a in arts
        ]
        try:
            p = plot_family_delta(run_dicts2, figs_dir)
            generated.append(p)
        except Exception:
            pass

    _write_comparison_md(arts, generated, output_dir)
    return output_dir


def _write_comparison_md(arts, generated, output_dir):
    lines = ["# FELIX Comparison Report", "", "## Runs", ""]
    for a in arts:
        lines.append(f"- `{a.run_id}` — {a.run_dir}")
    lines += ["", "## Metrics", "", "| Metric |" + "|".join(f" {a.run_id} " for a in arts) + "|", "| --- |" + "| --- |" * len(arts)]
    keys = [
        ("exact_task_solve_rate",   "Exact solve rate"),
        ("exact_hypothesis_recall", "Hypothesis recall"),
        ("final_test_accuracy",     "Test accuracy"),
        ("junk_hypothesis_rate",    "Junk rate"),
    ]
    for key, label in keys:
        vals = [f" {float(a.metrics[key]):.4f} " if key in a.metrics else " — " for a in arts]
        lines.append(f"| {label} |" + "|".join(vals) + "|")
    lines += ["", "## Figures", ""]
    for p in generated:
        rel = p.relative_to(output_dir) if p.is_relative_to(output_dir) else p
        lines.append(f"- [{p.name}]({rel})")
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n")
