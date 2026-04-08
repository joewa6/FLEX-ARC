from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    out.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(out)


def collect_run_diagnostics(run_dir: Path) -> dict[str, Any]:
    predictions = _read_jsonl(run_dir / "predictions.jsonl")
    candidates = _read_jsonl(run_dir / "candidate_explanations.jsonl")
    search = _read_jsonl(run_dir / "search_summary.jsonl")
    trace_hist = Counter(row.get("selected_trace") for row in predictions)
    schema_hist = Counter(row.get("selected_schema") for row in predictions)
    failure_hist = Counter(row.get("failure_reason") for row in predictions)
    candidate_trace_hist = Counter(row.get("trace_id") for row in candidates)
    candidate_schema_hist = Counter(row.get("schema_id") for row in candidates)
    source_hist = Counter(row.get("selected_candidate_source") for row in predictions)
    fallback_tasks = [row.get("task_id") for row in predictions if row.get("fallback_trace")]
    shape_mismatch_tasks = [row.get("task_id") for row in predictions if row.get("failure_reason") == "output_shape_mismatch"]
    unsolved = [row.get("task_id") for row in predictions if not row.get("task_solved")]
    revision_hist = Counter(action for row in search for action in row.get("revision_history", []))
    return {
        "run_dir": str(run_dir),
        "trace_hist": trace_hist,
        "schema_hist": schema_hist,
        "failure_hist": failure_hist,
        "candidate_trace_hist": candidate_trace_hist,
        "candidate_schema_hist": candidate_schema_hist,
        "source_hist": source_hist,
        "fallback_tasks": fallback_tasks,
        "shape_mismatch_tasks": shape_mismatch_tasks,
        "unsolved": unsolved,
        "revision_hist": revision_hist,
    }


def write_overnight_report(benchmark_csv: str | Path, output: str | Path) -> Path:
    benchmark_csv = Path(benchmark_csv)
    output = Path(output)
    rows: list[dict[str, str]] = []
    if benchmark_csv.exists():
        with benchmark_csv.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    by_variant: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_variant[row.get("variant", "unknown")].append(row)

    lines = ["# FLEX-ARC Overnight Report", ""]
    if rows:
        lines.append("## Aggregate Metrics")
        metric_rows = []
        for variant, items in sorted(by_variant.items()):
            metric_rows.append(
                [
                    variant,
                    len(items),
                    _mean(items, "exact_task_solve_rate"),
                    _mean(items, "exact_train_pair_consistency_rate"),
                    _mean(items, "fallback_trace_rate"),
                    _mean(items, "dead_copy_trace_rate"),
                    _mean(items, "average_search_steps"),
                ]
            )
        lines.append(_table(["variant", "runs", "solve_rate", "train_consistency", "fallback_rate", "dead_copy_rate", "avg_steps"], metric_rows))
        lines.append("")

    diagnostics = [collect_run_diagnostics(Path(row["run_dir"])) for row in rows if row.get("run_dir")]
    for diag in diagnostics:
        lines.append(f"## Run: `{diag['run_dir']}`")
        lines.append("")
        lines.append("### Selected Schemas")
        lines.append(_table(["schema", "count"], [[k, v] for k, v in diag["schema_hist"].most_common(20)]))
        lines.append("")
        lines.append("### Selected Traces")
        lines.append(_table(["trace", "count"], [[k, v] for k, v in diag["trace_hist"].most_common(20)]))
        lines.append("")
        lines.append("### Failure Reasons")
        lines.append(_table(["failure", "count"], [[k, v] for k, v in diag["failure_hist"].most_common(20)]))
        lines.append("")
        lines.append("### Candidate Trace Histogram")
        lines.append(_table(["trace", "count"], [[k, v] for k, v in diag["candidate_trace_hist"].most_common(20)]))
        lines.append("")
        lines.append("### Candidate Source Histogram")
        lines.append(_table(["source", "count"], [[k, v] for k, v in diag["source_hist"].most_common(20)]))
        lines.append("")
        if diag["fallback_tasks"]:
            lines.append("### Fallback Tasks")
            lines.append("\n".join(f"- `{task_id}`" for task_id in diag["fallback_tasks"][:100]))
            lines.append("")
        if diag["shape_mismatch_tasks"]:
            lines.append("### Output Shape Mismatch Tasks")
            lines.append("\n".join(f"- `{task_id}`" for task_id in diag["shape_mismatch_tasks"][:100]))
            lines.append("")
        if diag["unsolved"]:
            lines.append("### Unsolved Tasks")
            lines.append("\n".join(f"- `{task_id}`" for task_id in diag["unsolved"][:100]))
            lines.append("")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def _mean(rows: list[dict[str, str]], key: str) -> str:
    values = [float(row[key]) for row in rows if row.get(key) not in {None, ""}]
    return f"{sum(values) / max(1, len(values)):.4f}"
