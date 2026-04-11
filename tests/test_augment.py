from __future__ import annotations

from flex_arc.augment.grid_transforms import GridTransform, apply_grid_transform, inverse_grid_transform
from flex_arc.augment.task_perspectives import generate_task_perspectives
from flex_arc.data.types import ArcPair, ArcTask


def test_dihedral_inverse_roundtrip() -> None:
    grid = [[1, 2], [3, 4]]
    transform = GridTransform("rotate", {"k": 1})
    restored = apply_grid_transform(apply_grid_transform(grid, transform), inverse_grid_transform(transform))
    assert restored == grid


def test_generate_perspectives_respects_disabled_default() -> None:
    task = ArcTask("t", "unit", "train", [ArcPair([[1]], [[1]])], [ArcPair([[2]], [[2]])])
    perspectives = generate_task_perspectives(task, {"enabled": False})
    assert [perspective.name for perspective in perspectives] == ["identity"]


def test_generate_perspectives_can_add_canonical_color_view() -> None:
    task = ArcTask("t", "unit", "train", [ArcPair([[3, 0]], [[4, 0]])], [ArcPair([[3, 3]], [[4, 4]])])
    perspectives = generate_task_perspectives(task, {"enabled": True, "canonicalize_colors": True, "max_perspectives": 3})
    assert any(perspective.name == "canonical_colors" for perspective in perspectives)
