from __future__ import annotations

from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.operators.execution import execute_trace
from flex_arc.traces.factory import infer_color_map, infer_crop_background, make_trace_candidates


def test_trace_generation_infers_color_map() -> None:
    task = ArcTask("cmap", "unit", "train", [ArcPair([[1, 0]], [[2, 0]])], [ArcPair([[1]], [[2]])])
    assert infer_color_map(task) == {1: 2, 0: 0}
    trace = make_trace_candidates(task, "consistent_color_map")[0].trace
    assert execute_trace([[1, 0]], trace) == [[2, 0]]


def test_trace_generation_infers_crop_background() -> None:
    task = ArcTask("crop", "unit", "train", [ArcPair([[0, 3, 0]], [[3]])], [ArcPair([[0, 4, 0]], [[4]])])
    assert infer_crop_background(task) == 0

