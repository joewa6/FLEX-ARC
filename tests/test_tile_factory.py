from __future__ import annotations

from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.operators.execution import execute_trace
from flex_arc.traces.factory import infer_tile_pattern_traces


def test_tile_factory_infers_whole_grid_horizontal_repeat() -> None:
    task = ArcTask(
        "tile",
        "unit",
        "train",
        [ArcPair([[1, 0]], [[1, 0, 1, 0]])],
        [ArcPair([[2, 0]], [[2, 0, 2, 0]])],
    )
    traces = infer_tile_pattern_traces(task)
    assert traces
    assert traces[0].trace.nodes[0].operator == "tile_pattern"
    assert execute_trace(task.train_pairs[0].input, traces[0].trace) == task.train_pairs[0].output


def test_tile_factory_rejects_non_integer_mismatch() -> None:
    task = ArcTask(
        "tile_bad",
        "unit",
        "train",
        [ArcPair([[1, 0]], [[1, 0, 1]])],
        [ArcPair([[1, 0]], [[1, 0, 1]])],
    )
    assert infer_tile_pattern_traces(task) == []
