from __future__ import annotations

from copy import deepcopy
from typing import Any

from flex_arc.traces.inference import apply_selector, crop_bbox as crop_grid_bbox, expand_bbox, selected_bbox

Grid = list[list[int]]


def copy_grid(grid: Grid, params: dict[str, Any] | None = None) -> Grid:
    return [row[:] for row in grid]


def recolor(grid: Grid, params: dict[str, Any]) -> Grid:
    source = params["source"]
    target = params["target"]
    return [[target if value == source else value for value in row] for row in grid]


def recolor_mask(grid: Grid, params: dict[str, Any]) -> Grid:
    source = params.get("source")
    target = int(params["target"])
    cells = set(apply_selector(grid, params["selector"]))
    out = copy_grid(grid)
    for r, c in cells:
        if source is None or out[r][c] == int(source):
            out[r][c] = target
    return out


def color_map(grid: Grid, params: dict[str, Any]) -> Grid:
    mapping = {int(k): int(v) for k, v in params["mapping"].items()}
    return [[mapping.get(value, value) for value in row] for row in grid]


def translate(grid: Grid, params: dict[str, Any]) -> Grid:
    dr = int(params.get("dr", 0))
    dc = int(params.get("dc", 0))
    fill = int(params.get("fill", 0))
    h, w = len(grid), len(grid[0])
    out = [[fill for _ in range(w)] for _ in range(h)]
    for r in range(h):
        for c in range(w):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w:
                out[nr][nc] = grid[r][c]
    return out


def translate_mask(grid: Grid, params: dict[str, Any]) -> Grid:
    dr = int(params.get("dr", 0))
    dc = int(params.get("dc", 0))
    fill = int(params.get("fill", 0))
    cells = apply_selector(grid, params["selector"])
    h, w = len(grid), len(grid[0])
    out = copy_grid(grid)
    selected_values = [(r, c, grid[r][c]) for r, c in cells]
    for r, c, _ in selected_values:
        out[r][c] = fill
    for r, c, value in selected_values:
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w:
            out[nr][nc] = value
    return out


def reflect(grid: Grid, params: dict[str, Any]) -> Grid:
    axis = params.get("axis", "horizontal")
    if axis == "horizontal":
        return list(reversed(copy_grid(grid)))
    if axis == "vertical":
        return [list(reversed(row)) for row in grid]
    raise ValueError(f"Unknown reflection axis {axis!r}")


def rotate(grid: Grid, params: dict[str, Any]) -> Grid:
    k = int(params.get("k", 1)) % 4
    out = copy_grid(grid)
    for _ in range(k):
        out = [list(row) for row in zip(*out[::-1])]
    return out


def delete_color(grid: Grid, params: dict[str, Any]) -> Grid:
    color = int(params["color"])
    fill = int(params.get("fill", 0))
    return [[fill if value == color else value for value in row] for row in grid]


def fill(grid: Grid, params: dict[str, Any]) -> Grid:
    value = int(params["value"])
    return [[value for _ in row] for row in grid]


def resize_fill(grid: Grid, params: dict[str, Any]) -> Grid:
    height = int(params["height"])
    width = int(params["width"])
    value = int(params["value"])
    return [[value for _ in range(width)] for _ in range(height)]


def crop_bbox(grid: Grid, params: dict[str, Any]) -> Grid:
    r0, c0, r1, c1 = params["bbox"]
    return deepcopy([row[c0:c1] for row in grid[r0:r1]])


def crop_object_bbox(grid: Grid, params: dict[str, Any]) -> Grid:
    bbox = selected_bbox(grid, params["selector"])
    if bbox is None:
        return [[int(params.get("background", 0))]]
    expanded = expand_bbox(bbox, params.get("margin", 0), (len(grid), len(grid[0])))
    return crop_grid_bbox(grid, expanded)


def extract_nonzero_bbox(grid: Grid, params: dict[str, Any] | None = None) -> Grid:
    background = int((params or {}).get("background", 0))
    cells = [(r, c) for r, row in enumerate(grid) for c, value in enumerate(row) if value != background]
    if not cells:
        return [[background]]
    rows = [r for r, _ in cells]
    cols = [c for _, c in cells]
    return crop_bbox(grid, {"bbox": (min(rows), min(cols), max(rows) + 1, max(cols) + 1)})


def tile(grid: Grid, params: dict[str, Any]) -> Grid:
    rows = int(params.get("rows", 1))
    cols = int(params.get("cols", 1))
    return [row * cols for _ in range(rows) for row in grid]


def tile_pattern(grid: Grid, params: dict[str, Any]) -> Grid:
    bbox = params.get("source_bbox")
    motif = crop_grid_bbox(grid, tuple(bbox)) if bbox is not None else copy_grid(grid)
    rows = int(params.get("rows", 1))
    cols = int(params.get("cols", 1))
    return [row * cols for _ in range(rows) for row in motif]


def mask_tile_pattern(grid: Grid, params: dict[str, Any]) -> Grid:
    background = int(params.get("background", 0))
    bbox = params.get("source_bbox")
    motif = crop_grid_bbox(grid, tuple(bbox)) if bbox is not None else copy_grid(grid)
    motif_h, motif_w = len(motif), len(motif[0])
    out_h, out_w = len(grid) * motif_h, len(grid[0]) * motif_w
    out = [[background for _ in range(out_w)] for _ in range(out_h)]
    for r, row in enumerate(grid):
        for c, value in enumerate(row):
            if value == background:
                continue
            for mr, motif_row in enumerate(motif):
                for mc, motif_value in enumerate(motif_row):
                    out[r * motif_h + mr][c * motif_w + mc] = value if motif_value != background else background
    return out
