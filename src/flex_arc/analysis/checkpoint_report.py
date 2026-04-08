from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from flex_arc.memory.schema_stats import SchemaStatsStore
from flex_arc.memory.trace_fragments import TraceFragmentStore
from flex_arc.utils.serialization import read_json, read_jsonl


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    out.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(out)


def write_checkpoint_report(run_dir: str | Path, output: str | Path | None = None) -> Path:
    run_dir = Path(run_dir)
    output = Path(output) if output is not None else run_dir / "checkpoint_report.md"
    summary = read_json(run_dir / "summary.json") if (run_dir / "summary.json").exists() else {}
    episodes = read_jsonl(run_dir / "episodes.jsonl") if (run_dir / "episodes.jsonl").exists() else []
    checkpoints = read_jsonl(run_dir / "checkpoints.jsonl") if (run_dir / "checkpoints.jsonl").exists() else []
    schema_path = Path(summary.get("schema_stats_path", "outputs/memory/schema_stats/schema_stats.jsonl"))
    fragment_path = Path(summary.get("trace_fragments_path", "outputs/memory/trace_fragments/trace_fragments.jsonl"))
    schema_stats = SchemaStatsStore(schema_path) if schema_path.exists() else None
    fragments = TraceFragmentStore(fragment_path) if fragment_path.exists() else None

    lines = ["# FLEX-ARC Continual Checkpoint Report", ""]
    lines.append("## Summary")
    lines.append(
        _table(
            ["episodes", "accepted_writes", "solved_writes", "dead_copy_rate", "fallback_rate", "checkpoints"],
            [
                [
                    summary.get("episodes", len(episodes)),
                    summary.get("accepted_writes", 0),
                    summary.get("solved_writes", 0),
                    f"{float(summary.get('dead_copy_rate', 0.0)):.4f}",
                    f"{float(summary.get('fallback_rate', 0.0)):.4f}",
                    len(checkpoints),
                ]
            ],
        )
    )
    lines.append("")
    if episodes:
        lines.append("## Episode Outcomes")
        lines.append(
            _table(
                ["task_id", "accepted", "reason", "score", "consistency", "schema", "trace", "failure"],
                [
                    [
                        row.get("task_id"),
                        row.get("accepted"),
                        row.get("decision_reason"),
                        f"{float(row.get('score', 0.0)):.3f}",
                        f"{float(row.get('train_consistency', 0.0)):.3f}",
                        row.get("schema_id"),
                        row.get("trace_id"),
                        row.get("failure_tag"),
                    ]
                    for row in episodes[-50:]
                ],
            )
        )
        lines.append("")
    if schema_stats:
        lines.append("## Schema Leaderboard")
        lines.append(
            _table(
                ["schema", "attempted", "solved", "near_miss", "avg_consistency", "dead_copy_rate", "fallback_rate"],
                [
                    [
                        item.schema_id,
                        item.attempted_count,
                        item.solved_count,
                        item.near_miss_count,
                        f"{item.average_consistency:.3f}",
                        f"{item.average_dead_copy_rate:.3f}",
                        f"{item.average_fallback_rate:.3f}",
                    ]
                    for item in schema_stats.leaderboard()[:20]
                ],
            )
        )
        lines.append("")
    if fragments:
        lines.append("## Trace Fragment Leaderboard")
        lines.append(
            _table(
                ["fragment", "signature", "usage", "success", "avg_delta", "linked_schemas"],
                [
                    [
                        item.fragment_id,
                        item.operator_sequence_signature,
                        item.usage_count,
                        item.success_count,
                        f"{item.average_consistency_delta:.3f}",
                        ",".join(item.linked_schemas[:4]),
                    ]
                    for item in sorted(fragments.all(), key=lambda f: (f.success_count, f.usage_count), reverse=True)[:20]
                ],
            )
        )
        lines.append("")
    if checkpoints:
        lines.append("## Frozen Validation Checkpoints")
        lines.append(
            _table(
                ["episode", "checkpoint_dir", "accepted_batch_size", "rollback", "reason", "solve_rate", "dead_copy_rate"],
                [
                    [
                        row.get("episode"),
                        row.get("checkpoint_dir"),
                        row.get("accepted_batch_size"),
                        row.get("rollback"),
                        row.get("rollback_reason"),
                        row.get("solve_rate"),
                        row.get("dead_copy_rate"),
                    ]
                    for row in checkpoints
                ],
            )
        )
        lines.append("")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output
