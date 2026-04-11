from __future__ import annotations

from collections import Counter
from pathlib import Path

from flex_arc.utils.serialization import read_jsonl, write_json


def write_hypothesis_error_buckets(run_dir: str | Path, output: str | Path | None = None) -> Path:
    run_dir = Path(run_dir)
    output = Path(output) if output is not None else run_dir / "hypothesis_error_buckets.json"
    rows = [row for row in read_jsonl(run_dir / "search_summary.jsonl") if "dominant_failure" in row]
    report = {
        "failure_histogram": dict(Counter(row.get("dominant_failure") or "exact" for row in rows)),
        "template_histogram": dict(Counter(row.get("template_type", "unknown") for row in rows)),
        "binding_rule_histogram": dict(Counter(row.get("binding_rule_type", "unknown") for row in rows)),
    }
    write_json(output, report)
    return output
