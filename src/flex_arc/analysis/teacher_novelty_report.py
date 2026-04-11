from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from flex_arc.utils.serialization import read_json, read_jsonl, write_json


def write_teacher_novelty_report(run_dir: str | Path, output: str | Path | None = None) -> Path:
    run_dir = Path(run_dir)
    raw_rows = read_jsonl(run_dir / "teacher_candidates_raw.jsonl") if (run_dir / "teacher_candidates_raw.jsonl").exists() else []
    deduped_rows = read_jsonl(run_dir / "teacher_candidates_deduped.jsonl") if (run_dir / "teacher_candidates_deduped.jsonl").exists() else []
    ranked_rows = read_jsonl(run_dir / "teacher_candidates_ranked.jsonl") if (run_dir / "teacher_candidates_ranked.jsonl").exists() else []
    novelty_summary = read_json(run_dir / "novelty_summary.json") if (run_dir / "novelty_summary.json").exists() else {}

    output = Path(output) if output is not None else run_dir / "teacher_novelty_report.json"
    report: dict[str, Any] = {
        "raw_candidates": len(raw_rows),
        "deduped_candidates": len(deduped_rows),
        "ranked_candidates": len(ranked_rows),
        "collapse_ratio": 1.0 - (len(deduped_rows) / max(1, len(raw_rows))) if raw_rows else 0.0,
        "non_shell_novel_ranked": sum(1 for row in ranked_rows if row.get("novelty_reason") == "teacher_only_novel"),
        "novelty_reason_histogram": dict(Counter(str(row.get("novelty_reason", "unknown")) for row in ranked_rows)),
        "ranked_source_histogram": dict(Counter(str(row.get("teacher_source", "unknown")) for row in ranked_rows)),
        "ranked_family_histogram": dict(Counter(str(row.get("template_family", "unknown")) for row in ranked_rows)),
        "novelty_summary": novelty_summary,
    }
    write_json(output, report)
    return output
