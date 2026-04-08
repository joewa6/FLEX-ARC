from __future__ import annotations

from flex_arc.consistency.engine import evaluate_trace_consistency
from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.traces.types import TraceGraph, TraceNode


def test_consistency_scores_exact_trace() -> None:
    task = ArcTask("copy", "unit", "train", [ArcPair([[1]], [[1]])], [ArcPair([[2]], [[2]])])
    trace = TraceGraph(nodes=[TraceNode("n0", "copy", {})])
    result = evaluate_trace_consistency(task, trace)
    assert result.exact_train_consistency == 1.0
    assert not result.failures

