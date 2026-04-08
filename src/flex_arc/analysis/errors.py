from __future__ import annotations

from collections import Counter
from pathlib import Path

from flex_arc.utils.serialization import read_jsonl, write_json


def summarize_errors(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    rows = read_jsonl(run_dir / "predictions.jsonl")
    modes = Counter()
    failures = []
    for row in rows:
        if not row["task_solved"]:
            modes[row.get("solver", "unknown")] += 1
            failures.append({"task_id": row["task_id"], "solver": row.get("solver"), "train_consistency": row.get("train_consistency")})
    summary = {"failed_tasks": len(failures), "failure_modes_by_solver": dict(modes), "failures": failures}
    write_json(run_dir / "error_summary.json", summary)
    return summary

