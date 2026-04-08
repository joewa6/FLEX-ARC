from __future__ import annotations

from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.operators.execution import execute_trace
from flex_arc.traces.factory import infer_crop_object_traces


def test_crop_factory_infers_selected_component_bbox() -> None:
    task = ArcTask(
        "crop_component",
        "unit",
        "train",
        [ArcPair([[0, 0, 0], [0, 4, 4], [0, 0, 0]], [[4, 4]])],
        [ArcPair([[0, 0, 0], [5, 5, 0], [0, 0, 0]], [[5, 5]])],
    )
    traces = infer_crop_object_traces(task)
    assert traces
    assert traces[0].trace.nodes[0].operator == "crop_object_bbox"
    assert execute_trace(task.train_pairs[0].input, traces[0].trace) == task.train_pairs[0].output


def test_crop_factory_infers_margin_crop() -> None:
    task = ArcTask(
        "crop_margin",
        "unit",
        "train",
        [ArcPair([[0, 0, 0], [0, 4, 0], [0, 0, 0]], [[0, 0, 0], [0, 4, 0], [0, 0, 0]])],
        [ArcPair([[0, 0, 0], [0, 5, 0], [0, 0, 0]], [[0, 0, 0], [0, 5, 0], [0, 0, 0]])],
    )
    traces = infer_crop_object_traces(task)
    assert any(t.metadata and t.metadata.get("margin") == 1 for t in traces)

