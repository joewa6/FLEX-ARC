from __future__ import annotations

from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.proposer.base import ProposedTrace
from flex_arc.proposer.ranking import RankingConfig, score_candidate_explanation
from flex_arc.proposer.verification import verify_candidate
from flex_arc.traces.types import TraceGraph, TraceNode


def test_verifier_detects_exact_train_consistency() -> None:
    task = ArcTask("copy", "unit", "train", [ArcPair([[1]], [[1]])], [ArcPair([[2]], [[2]])])
    candidate = ProposedTrace("c0", "parse", "identity", TraceGraph([TraceNode("n0", "copy", {})]), "symbolic", 0.1, {"trace_id": "copy"})
    result = verify_candidate(task, candidate)
    assert result.exact_train_consistency == 1.0
    assert result.failure_tags == []


def test_ranking_penalizes_dead_copy() -> None:
    task = ArcTask("not_copy", "unit", "train", [ArcPair([[1]], [[2]])], [ArcPair([[1]], [[2]])])
    candidate = ProposedTrace("c0", "parse", "identity", TraceGraph([TraceNode("n0", "copy", {})]), "symbolic", 0.1, {"trace_id": "copy"})
    result = verify_candidate(task, candidate)
    assert result.failure_tags[0] == "dead_copy"
    assert score_candidate_explanation(result, RankingConfig(dead_copy_penalty=2.0)) < -1.0
