from __future__ import annotations

from flex_arc.memory.episode_store import EpisodeRecord
from flex_arc.library.distill import promote_fragments
from flex_arc.traces.types import TraceGraph, TraceNode


def _episode(task_id: str, *, trace_id: str = "recolor_color", dead_copy: bool = False, fallback: bool = False) -> EpisodeRecord:
    return EpisodeRecord(
        task_id=task_id,
        dataset="unit",
        split="train",
        timestamp=f"2026-04-08T00:00:0{task_id[-1]}+00:00",
        parse_id="parse",
        parse_signature={},
        schema_id="object_recolor",
        trace_id=trace_id,
        trace_graph=TraceGraph([TraceNode("n0", "recolor_mask", {"target": 2})]),
        trace_fragments=["recolor_mask"],
        score=1.0,
        score_breakdown={},
        solved=True,
        train_consistency=1.0,
        compactness=1.0,
        dead_copy=dead_copy,
        fallback=fallback,
        failure_tag=None,
        output_shape_mismatch=False,
        metadata={},
    )


def test_fragments_promote_only_after_threshold_and_skip_dead_copy() -> None:
    promoted = promote_fragments([_episode("t1"), _episode("t2"), _episode("t3"), _episode("t4", dead_copy=True)], threshold=3)
    assert len(promoted) == 1
    assert promoted[0].promoted
    assert promoted[0].operator_signature == "recolor_mask"
