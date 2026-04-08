from __future__ import annotations

from flex_arc.consistency.types import CandidateExplanation, ConsistencyResult
from flex_arc.traces.types import TraceGraph, TraceNode


def test_candidate_explanation_serializes_to_plain_dict() -> None:
    consistency = ConsistencyResult(1.0, 1.0, 1.0, [], 0.95, None)
    candidate = CandidateExplanation(
        candidate_id="c0",
        task_id="task",
        parse_id="components",
        schema_id="identity",
        trace_id="copy",
        trace=TraceGraph([TraceNode("n0", "copy", {})]),
        train_predictions=[[[1]]],
        test_predictions=[[[2]]],
        consistency=consistency,
        compactness=1.0,
        score=0.95,
    )
    row = candidate.to_dict()
    assert row["candidate_id"] == "c0"
    assert row["consistency"]["ranking_score"] == 0.95
    assert row["trace"]["nodes"][0]["operator"] == "copy"

