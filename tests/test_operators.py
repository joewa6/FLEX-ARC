from __future__ import annotations

from flex_arc.operators.registry import default_operator_registry


def test_operator_registry_executes_recolor_and_rotate() -> None:
    registry = default_operator_registry()
    assert registry["recolor"].execute([[1, 2]], {"source": 1, "target": 3}) == [[3, 2]]
    assert registry["rotate"].execute([[1, 2], [3, 4]], {"k": 1}) == [[3, 1], [4, 2]]


def test_operator_registry_executes_mask_ops() -> None:
    registry = default_operator_registry()
    selector = {"type": "position", "color": 1, "relation": "top"}
    assert registry["recolor_mask"].execute([[1, 0], [0, 1]], {"source": 1, "target": 2, "selector": selector}) == [[2, 0], [0, 1]]
    assert registry["translate_mask"].execute([[0, 1, 0], [0, 0, 0]], {"selector": {"type": "color", "color": 1}, "dr": 1, "dc": 0, "fill": 0}) == [[0, 0, 0], [0, 1, 0]]
    assert registry["crop_object_bbox"].execute([[0, 0, 0], [0, 3, 0], [0, 0, 0]], {"selector": {"type": "color", "color": 3}, "margin": 0, "background": 0}) == [[3]]
    assert registry["tile_pattern"].execute([[1, 0]], {"source_bbox": None, "rows": 1, "cols": 2}) == [[1, 0, 1, 0]]
