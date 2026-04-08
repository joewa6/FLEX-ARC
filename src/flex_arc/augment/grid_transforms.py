from __future__ import annotations

from dataclasses import dataclass

from flex_arc.data.types import Grid


@dataclass(frozen=True)
class GridTransform:
    name: str
    params: dict


def rotate_grid(grid: Grid, k: int) -> Grid:
    out = [row[:] for row in grid]
    for _ in range(k % 4):
        out = [list(row) for row in zip(*out[::-1])]
    return out


def reflect_grid(grid: Grid, axis: str) -> Grid:
    if axis == "horizontal":
        return list(reversed([row[:] for row in grid]))
    if axis == "vertical":
        return [list(reversed(row)) for row in grid]
    raise ValueError(f"Unknown reflection axis {axis!r}")


def recolor_grid(grid: Grid, mapping: dict[int, int]) -> Grid:
    return [[mapping.get(value, value) for value in row] for row in grid]


def invert_color_mapping(mapping: dict[int, int]) -> dict[int, int]:
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Color mapping is not invertible")
    return {dst: src for src, dst in mapping.items()}


def apply_grid_transform(grid: Grid, transform: GridTransform) -> Grid:
    if transform.name == "identity":
        return [row[:] for row in grid]
    if transform.name == "rotate":
        return rotate_grid(grid, int(transform.params.get("k", 1)))
    if transform.name == "reflect":
        return reflect_grid(grid, str(transform.params.get("axis", "horizontal")))
    if transform.name == "color_map":
        return recolor_grid(grid, {int(k): int(v) for k, v in transform.params["mapping"].items()})
    raise ValueError(f"Unknown grid transform {transform.name!r}")


def inverse_grid_transform(transform: GridTransform) -> GridTransform:
    if transform.name == "identity":
        return transform
    if transform.name == "rotate":
        return GridTransform("rotate", {"k": (-int(transform.params.get("k", 1))) % 4})
    if transform.name == "reflect":
        return transform
    if transform.name == "color_map":
        return GridTransform("color_map", {"mapping": invert_color_mapping({int(k): int(v) for k, v in transform.params["mapping"].items()})})
    raise ValueError(f"Unknown grid transform {transform.name!r}")
