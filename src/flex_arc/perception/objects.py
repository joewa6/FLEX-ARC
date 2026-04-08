from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

Grid = list[list[int]]
Mask = list[list[bool]]
BBox = tuple[int, int, int, int]  # row_min, col_min, row_max_exclusive, col_max_exclusive


@dataclass(frozen=True)
class ObjectProposal:
    mask: Mask
    color: int | None
    bbox: BBox
    area: int
    centroid: tuple[float, float]
    confidence: float
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ObjectWorld:
    objects: list[ObjectProposal]
    background_color: int
    score: float
    parse_id: str
    source: str


def mask_from_cells(height: int, width: int, cells: list[tuple[int, int]]) -> Mask:
    mask = [[False for _ in range(width)] for _ in range(height)]
    for r, c in cells:
        mask[r][c] = True
    return mask

