from __future__ import annotations

from flex_arc.analysis.proposal_recall import classify_candidate_family, classify_task_family, run_proposal_recall_diagnostics
from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.proposer.base import ProposedTrace
from flex_arc.traces.types import TraceGraph, TraceNode
from flex_arc.utils.serialization import read_json, read_jsonl, write_jsonl


def _config() -> dict:
    return {
        "model": {"solver": "baseline_plus_proposer", "max_candidate_parses": 2},
        "search": {"max_steps": 40, "retrieval_top_k": 6, "beam_width": 8, "dead_copy_penalty": 1.0, "fallback_penalty": 0.75},
        "proposer": {"max_total_candidates": 40, "max_candidates_per_schema": 12, "allow_fallback": False},
        "memory": {"updates_enabled": False, "schema_enabled": True},
        "ranking": {"shape_mismatch_penalty": 0.25, "special_case_penalty": 0.25},
    }


def test_classifies_recolor_task_and_candidate_family() -> None:
    task = ArcTask("recolor", "unit", "train", [ArcPair([[0, 1]], [[0, 2]])], [ArcPair([[1, 0]], [[2, 0]])])
    candidate = ProposedTrace(
        "c0",
        "p0",
        "object_recolor",
        TraceGraph([TraceNode("n0", "recolor_mask", {"source": 1, "target": 2, "selector": {"type": "color", "color": 1}})]),
        "unit",
        1.0,
        {"trace_id": "recolor_color"},
    )
    assert classify_task_family(task) == "recolor_like"
    assert classify_candidate_family(candidate) == "recolor_like"


def test_proposal_recall_writes_expected_artifacts(tmp_path) -> None:
    task = ArcTask(
        "recolor",
        "unit",
        "train",
        [ArcPair([[0, 1], [0, 0]], [[0, 2], [0, 0]])],
        [ArcPair([[1, 0], [0, 0]], [[2, 0], [0, 0]])],
    )
    processed = tmp_path / "processed" / "unit"
    write_jsonl(processed / "train.jsonl", [task.to_dict()])

    output_dir = tmp_path / "proposal_recall"
    result = run_proposal_recall_diagnostics(
        _config(),
        dataset="unit",
        split="train",
        processed_root=tmp_path / "processed",
        output_dir=output_dir,
        candidate_budget=20,
    )

    assert result.output_dir == output_dir
    summary = read_json(output_dir / "proposal_recall_summary.json")
    task_rows = read_jsonl(output_dir / "proposal_recall_tasks.jsonl")
    candidate_rows = read_jsonl(output_dir / "proposal_recall_candidates.jsonl")
    assert summary["total_tasks"] == 1
    assert task_rows[0]["exact_candidate_count"] >= 1
    assert task_rows[0]["top_k_exact_recall"]["20"]
    assert any(row["candidate_family"] == "recolor_like" for row in candidate_rows)
    assert (output_dir / "proposal_recall_report.md").exists()
