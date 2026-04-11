"""
Teacher source effectiveness analysis.

Summarizes:
- teacher source effectiveness (exact/near counts per source)
- source-by-family gains
- junk/survivor ratios
- perspective effectiveness
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from flex_arc.utils.serialization import read_jsonl, write_json


def write_teacher_report(run_dir: str | Path, output: str | Path | None = None) -> Path:
    """
    Build a teacher effectiveness report from a harvest run directory.

    Reads harvest_rows.jsonl and writes teacher_report.json.
    """
    run_dir = Path(run_dir)
    harvest_path = run_dir / "harvest_rows.jsonl"
    if not harvest_path.exists():
        raise FileNotFoundError(f"No harvest_rows.jsonl found in {run_dir}")

    output = Path(output) if output is not None else run_dir / "teacher_report.json"
    rows = read_jsonl(harvest_path)

    if not rows:
        report: dict[str, Any] = {
            "total_rows": 0,
            "survived_exact": 0,
            "survived_near": 0,
            "sources": {},
            "family_by_source": {},
            "perspective_summary": {},
            "junk_rate": 0.0,
            "exact_rate": 0.0,
            "near_rate": 0.0,
        }
        write_json(output, report)
        return output

    # Overall stats
    total = len(rows)
    survived_exact = sum(1 for r in rows if r.get("survived_exact"))
    survived_near = sum(1 for r in rows if r.get("survived_near") and not r.get("survived_exact"))
    junk = sum(1 for r in rows if r.get("outcome_label") == "junk_hypothesis")

    # Per-source stats
    sources = sorted(set(str(r.get("teacher_source", "shell")) for r in rows))
    source_stats: dict[str, dict[str, Any]] = {}
    for src in sources:
        src_rows = [r for r in rows if r.get("teacher_source") == src]
        src_total = len(src_rows)
        src_exact = sum(1 for r in src_rows if r.get("survived_exact"))
        src_near = sum(1 for r in src_rows if r.get("survived_near"))
        src_junk = sum(1 for r in src_rows if r.get("outcome_label") == "junk_hypothesis")
        source_stats[src] = {
            "total": src_total,
            "exact": src_exact,
            "near": src_near,
            "junk": src_junk,
            "exact_rate": src_exact / max(1, src_total),
            "near_rate": src_near / max(1, src_total),
            "junk_rate": src_junk / max(1, src_total),
            "repair_helped": sum(1 for r in src_rows if r.get("repair_label") == "repair_helped"),
        }

    # Source-by-family gains
    family_by_source: dict[str, dict[str, dict[str, Any]]] = {}
    for src in sources:
        src_rows = [r for r in rows if r.get("teacher_source") == src]
        family_map: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "exact": 0, "near": 0})
        for r in src_rows:
            family = str(r.get("template_family", "unknown"))
            family_map[family]["total"] += 1
            if r.get("survived_exact"):
                family_map[family]["exact"] += 1
            if r.get("survived_near"):
                family_map[family]["near"] += 1
        family_by_source[src] = {k: dict(v) for k, v in family_map.items()}

    # Perspective summary
    perspectives = sorted(set(str(r.get("source_perspective", "identity")) for r in rows))
    perspective_stats: dict[str, dict[str, Any]] = {}
    for pv in perspectives:
        pv_rows = [r for r in rows if r.get("source_perspective") == pv]
        pv_total = len(pv_rows)
        pv_exact = sum(1 for r in pv_rows if r.get("survived_exact"))
        perspective_stats[pv] = {
            "total": pv_total,
            "exact": pv_exact,
            "exact_rate": pv_exact / max(1, pv_total),
        }

    # Ranking score stats by source
    score_stats: dict[str, dict[str, float]] = {}
    for src in sources:
        src_rows = [r for r in rows if r.get("teacher_source") == src]
        scores_before = [float(r.get("ranking_score_before_repair", 0.0)) for r in src_rows]
        scores_after = [float(r.get("ranking_score_after_repair", 0.0)) for r in src_rows]
        score_stats[src] = {
            "mean_score_before_repair": mean(scores_before) if scores_before else 0.0,
            "mean_score_after_repair": mean(scores_after) if scores_after else 0.0,
        }

    # Outcome histogram
    outcome_hist = dict(Counter(str(r.get("outcome_label", "unknown")) for r in rows))
    binding_success = dict(Counter(r.get("binding_rule_type", "unknown") for r in rows if r.get("survived_exact")))

    report = {
        "total_rows": total,
        "survived_exact": survived_exact,
        "survived_near": survived_near,
        "junk": junk,
        "exact_rate": survived_exact / max(1, total),
        "near_rate": survived_near / max(1, total),
        "junk_rate": junk / max(1, total),
        "sources": source_stats,
        "score_stats": score_stats,
        "family_by_source": family_by_source,
        "perspective_summary": perspective_stats,
        "outcome_histogram": outcome_hist,
        "binding_type_of_exact_survivors": binding_success,
    }

    write_json(output, report)
    return output
