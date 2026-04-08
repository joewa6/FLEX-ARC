from __future__ import annotations

from flex_arc.memory.episode_store import EpisodeRecord
from flex_arc.memory.write_gate import WriteGateConfig, should_write_episode
from flex_arc.traces.types import TraceGraph, TraceNode


def _record(**kwargs) -> EpisodeRecord:
    base = {
        "task_id": "task",
        "dataset": "unit",
        "split": "train",
        "timestamp": "2026-04-08T00:00:00+00:00",
        "parse_id": "parse0",
        "parse_signature": {},
        "schema_id": "identity",
        "trace_id": "copy",
        "trace_graph": TraceGraph([TraceNode("n0", "copy", {})]),
        "trace_fragments": ["copy"],
        "score": 0.0,
        "score_breakdown": {},
        "solved": False,
        "train_consistency": 0.0,
        "compactness": 1.0,
        "dead_copy": True,
        "fallback": False,
        "failure_tag": "operator_output_mismatch",
        "output_shape_mismatch": False,
        "metadata": {},
    }
    base.update(kwargs)
    return EpisodeRecord(**base)


def test_write_gate_rejects_unsolved_dead_copy() -> None:
    decision = should_write_episode(_record(), config=WriteGateConfig(min_consistency=0.0))
    assert not decision.accepted
    assert decision.reason == "dead_copy_unsolved"


def test_write_gate_accepts_nonfallback_consistent_episode() -> None:
    record = _record(
        trace_id="recolor_mask",
        trace_graph=TraceGraph([TraceNode("n0", "recolor_mask", {"target": 2})]),
        trace_fragments=["recolor_mask"],
        solved=False,
        train_consistency=0.75,
        dead_copy=False,
        fallback=False,
    )
    decision = should_write_episode(record)
    assert decision.accepted
