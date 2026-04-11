from __future__ import annotations

from pathlib import Path
from statistics import mean
from typing import Any

from flex_arc.utils.serialization import read_jsonl, write_json, write_jsonl


def write_hypothesis_report(run_dir: str | Path, output: str | Path | None = None) -> Path:
    run_dir = Path(run_dir)
    output = Path(output) if output is not None else run_dir / "hypothesis_report.json"
    rows = read_jsonl(run_dir / "search_summary.jsonl")
    candidate_rows = read_jsonl(run_dir / "candidate_explanations.jsonl")
    hypothesis_rows = [row for row in rows if "template_type" in row]
    report = {
        "num_hypotheses": len(hypothesis_rows),
        "mean_exact_train_consistency": mean(row.get("exact_train_consistency", 0.0) for row in hypothesis_rows) if hypothesis_rows else 0.0,
        "mean_pair_consistency": mean(row.get("mean_pair_consistency", 0.0) for row in hypothesis_rows) if hypothesis_rows else 0.0,
        "repair_attempts": sum(len(row.get("repair_history", [])) for row in hypothesis_rows),
        "candidate_count": len(candidate_rows),
    }
    write_json(output, report)
    return output


def export_hypothesis_rows(run_dir: str | Path, output: str | Path | None = None) -> Path:
    run_dir = Path(run_dir)
    output = Path(output) if output is not None else run_dir / "hypothesis_rows.jsonl"
    rows = [row for row in read_jsonl(run_dir / "search_summary.jsonl") if "template_type" in row]
    write_jsonl(output, rows)
    return output
