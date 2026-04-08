from __future__ import annotations

from collections import Counter, deque
from typing import Any

from flex_arc.data.types import Grid

Cell = tuple[int, int]
BBox = tuple[int, int, int, int]


def grid_shape(grid: Grid) -> tuple[int, int]:
    return len(grid), len(grid[0])


def grid_colors(grid: Grid) -> set[int]:
    return {value for row in grid for value in row}


def infer_background(grid: Grid) -> int:
    return Counter(value for row in grid for value in row).most_common(1)[0][0]


def bbox_for_cells(cells: list[Cell]) -> BBox:
    rows = [r for r, _ in cells]
    cols = [c for _, c in cells]
    return (min(rows), min(cols), max(rows) + 1, max(cols) + 1)


def crop_bbox(grid: Grid, bbox: BBox) -> Grid:
    r0, c0, r1, c1 = bbox
    return [row[c0:c1] for row in grid[r0:r1]]


def component_cells(grid: Grid, background: int | None = None, color: int | None = None) -> list[list[Cell]]:
    h, w = grid_shape(grid)
    seen: set[Cell] = set()
    comps: list[list[Cell]] = []
    for r in range(h):
        for c in range(w):
            if (r, c) in seen:
                continue
            value = grid[r][c]
            if background is not None and value == background:
                seen.add((r, c))
                continue
            if color is not None and value != color:
                seen.add((r, c))
                continue
            q: deque[Cell] = deque([(r, c)])
            seen.add((r, c))
            cells: list[Cell] = []
            while q:
                cr, cc = q.popleft()
                cells.append((cr, cc))
                for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    if 0 <= nr < h and 0 <= nc < w and (nr, nc) not in seen and grid[nr][nc] == value:
                        if background is not None and grid[nr][nc] == background:
                            continue
                        if color is not None and grid[nr][nc] != color:
                            continue
                        seen.add((nr, nc))
                        q.append((nr, nc))
            comps.append(cells)
    return comps


def _component_relation_filter(components: list[list[Cell]], relation: str) -> list[list[Cell]]:
    if not components:
        return []
    bboxes = [bbox_for_cells(cells) for cells in components]
    if relation == "top":
        value = min(bbox[0] for bbox in bboxes)
        return [cells for cells, bbox in zip(components, bboxes) if bbox[0] == value]
    if relation == "bottom":
        value = max(bbox[2] for bbox in bboxes)
        return [cells for cells, bbox in zip(components, bboxes) if bbox[2] == value]
    if relation == "left":
        value = min(bbox[1] for bbox in bboxes)
        return [cells for cells, bbox in zip(components, bboxes) if bbox[1] == value]
    if relation == "right":
        value = max(bbox[3] for bbox in bboxes)
        return [cells for cells, bbox in zip(components, bboxes) if bbox[3] == value]
    if relation == "center":
        h = max(bbox[2] for bbox in bboxes)
        w = max(bbox[3] for bbox in bboxes)
        center = (h / 2, w / 2)
        distances = []
        for cells, bbox in zip(components, bboxes):
            cr = (bbox[0] + bbox[2]) / 2
            cc = (bbox[1] + bbox[3]) / 2
            distances.append((abs(cr - center[0]) + abs(cc - center[1]), cells))
        best = min(distance for distance, _ in distances)
        return [cells for distance, cells in distances if distance == best]
    return []


def apply_selector(grid: Grid, selector: dict[str, Any]) -> list[Cell]:
    kind = selector.get("type")
    if kind == "color":
        color = int(selector["color"])
        return [(r, c) for r, row in enumerate(grid) for c, value in enumerate(row) if value == color]
    if kind == "bbox":
        r0, c0, r1, c1 = selector["bbox"]
        return [(r, c) for r in range(r0, min(r1, len(grid))) for c in range(c0, min(c1, len(grid[0])))]
    if kind in {"component", "position"}:
        color = selector.get("color")
        background = selector.get("background")
        comps = component_cells(grid, background=background, color=color)
        if "area" in selector and selector["area"] is not None:
            comps = [cells for cells in comps if len(cells) == int(selector["area"])]
        if "bbox" in selector and selector["bbox"] is not None:
            bbox = tuple(selector["bbox"])
            comps = [cells for cells in comps if bbox_for_cells(cells) == bbox]
        if "bbox_shape" in selector and selector["bbox_shape"] is not None:
            height, width = selector["bbox_shape"]
            comps = [
                cells
                for cells in comps
                if (bbox_for_cells(cells)[2] - bbox_for_cells(cells)[0], bbox_for_cells(cells)[3] - bbox_for_cells(cells)[1]) == (height, width)
            ]
        relation = selector.get("relation")
        if kind == "position" and relation:
            comps = _component_relation_filter(comps, relation)
        return sorted({cell for cells in comps for cell in cells})
    return []


def selected_bbox(grid: Grid, selector: dict[str, Any]) -> BBox | None:
    cells = apply_selector(grid, selector)
    return bbox_for_cells(cells) if cells else None


def expand_bbox(bbox: BBox, margin: int | list[int] | tuple[int, ...], shape: tuple[int, int]) -> BBox:
    if isinstance(margin, int):
        mt = mr = mb = ml = margin
    else:
        mt, mr, mb, ml = margin
    h, w = shape
    r0, c0, r1, c1 = bbox
    return (max(0, r0 - mt), max(0, c0 - ml), min(h, r1 + mb), min(w, c1 + mr))
