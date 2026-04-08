from __future__ import annotations

from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.operators.execution import execute_trace
from flex_arc.search.baseline_plus import run_baseline_plus_search
from flex_arc.traces.factory import infer_object_recolor_traces, make_trace_candidates


def test_object_recolor_infers_selected_color_mask() -> None:
    task = ArcTask(
        "recolor_color",
        "unit",
        "train",
        [ArcPair([[1, 0], [1, 0]], [[2, 0], [2, 0]])],
        [ArcPair([[1, 1], [0, 0]], [[2, 2], [0, 0]])],
    )
    traces = infer_object_recolor_traces(task)
    assert traces
    assert traces[0].trace.nodes[0].operator == "recolor_mask"
    assert execute_trace(task.train_pairs[0].input, traces[0].trace) == task.train_pairs[0].output


def test_object_recolor_infers_topmost_component() -> None:
    task = ArcTask(
        "recolor_top",
        "unit",
        "train",
        [ArcPair([[1, 0], [0, 0], [1, 0]], [[2, 0], [0, 0], [1, 0]])],
        [ArcPair([[0, 1], [0, 0], [0, 1]], [[0, 2], [0, 0], [0, 1]])],
    )
    traces = infer_object_recolor_traces(task)
    assert any(t.metadata and t.metadata["selector"].get("relation") == "top" for t in traces)
    best = traces[0]
    assert execute_trace(task.test_pairs[0].input, best.trace) == task.test_pairs[0].output


def test_baseline_plus_recolor_diagnostic_uses_non_fallback_trace() -> None:
    task = ArcTask(
        "recolor_top",
        "unit",
        "train",
        [ArcPair([[1, 0], [0, 0], [1, 0]], [[2, 0], [0, 0], [1, 0]])],
        [ArcPair([[0, 1], [0, 0], [0, 1]], [[0, 2], [0, 0], [0, 1]])],
    )
    artifacts = run_baseline_plus_search(task, {"model": {"max_candidate_parses": 4}, "memory": {"updates_enabled": False}})
    assert artifacts.result.explanation is not None
    assert artifacts.result.explanation.trace_id != "object_recolor_fallback_copy"
    assert artifacts.result.explanation.test_predictions == [[[0, 2], [0, 0], [0, 1]]]


def test_object_recolor_ambiguous_selector_is_rejected_if_not_exact() -> None:
    task = ArcTask(
        "ambiguous",
        "unit",
        "train",
        [ArcPair([[1, 0], [0, 1]], [[2, 0], [0, 1]])],
        [ArcPair([[1, 0], [0, 1]], [[2, 0], [0, 1]])],
    )
    traces = make_trace_candidates(task, "object_recolor")
    assert all(execute_trace(task.train_pairs[0].input, trace.trace) == task.train_pairs[0].output for trace in traces if "fallback" not in trace.trace_id)

