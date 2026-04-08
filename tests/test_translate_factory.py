from __future__ import annotations

from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.operators.execution import execute_trace
from flex_arc.traces.factory import infer_translate_traces


def test_translate_factory_infers_single_object_displacement() -> None:
    task = ArcTask(
        "move",
        "unit",
        "train",
        [ArcPair([[0, 1, 0], [0, 0, 0]], [[0, 0, 0], [0, 1, 0]])],
        [ArcPair([[0, 1, 0], [0, 0, 0]], [[0, 0, 0], [0, 1, 0]])],
    )
    traces = infer_translate_traces(task)
    assert traces
    assert traces[0].trace.nodes[0].operator == "translate_mask"
    assert execute_trace(task.train_pairs[0].input, traces[0].trace) == task.train_pairs[0].output


def test_translate_factory_prefers_color_agnostic_unique_object() -> None:
    task = ArcTask(
        "move_color_changes",
        "unit",
        "train",
        [ArcPair([[0, 1, 0], [0, 0, 0]], [[0, 0, 0], [0, 1, 0]])],
        [ArcPair([[0, 2, 0], [0, 0, 0]], [[0, 0, 0], [0, 2, 0]])],
    )
    trace = infer_translate_traces(task)[0].trace
    assert trace.nodes[0].params["selector"].get("color") is None
    assert execute_trace(task.test_pairs[0].input, trace) == task.test_pairs[0].output


def test_translate_factory_rejects_inconsistent_displacement() -> None:
    task = ArcTask(
        "move_bad",
        "unit",
        "train",
        [
            ArcPair([[0, 1, 0], [0, 0, 0]], [[0, 0, 0], [0, 1, 0]]),
            ArcPair([[0, 1, 0], [0, 0, 0]], [[1, 0, 0], [0, 0, 0]]),
        ],
        [ArcPair([[0, 1, 0], [0, 0, 0]], [[0, 0, 0], [0, 1, 0]])],
    )
    assert infer_translate_traces(task) == []
