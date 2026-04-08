from __future__ import annotations

from collections import Counter, deque

from flex_arc.perception.objects import ObjectProposal, ObjectWorld, mask_from_cells

Grid = list[list[int]]


def infer_background_color(grid: Grid) -> int:
    counts = Counter(value for row in grid for value in row)
    return counts.most_common(1)[0][0]


def _component(grid: Grid, start: tuple[int, int], seen: set[tuple[int, int]]) -> list[tuple[int, int]]:
    h, w = len(grid), len(grid[0])
    color = grid[start[0]][start[1]]
    q: deque[tuple[int, int]] = deque([start])
    seen.add(start)
    cells: list[tuple[int, int]] = []
    while q:
        r, c = q.popleft()
        cells.append((r, c))
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < h and 0 <= nc < w and (nr, nc) not in seen and grid[nr][nc] == color:
                seen.add((nr, nc))
                q.append((nr, nc))
    return cells


def _proposal_from_cells(grid: Grid, cells: list[tuple[int, int]], *, label: str) -> ObjectProposal:
    h, w = len(grid), len(grid[0])
    rows = [r for r, _ in cells]
    cols = [c for _, c in cells]
    area = len(cells)
    r0, r1 = min(rows), max(rows) + 1
    c0, c1 = min(cols), max(cols) + 1
    color = grid[cells[0][0]][cells[0][1]]
    bbox_area = (r1 - r0) * (c1 - c0)
    return ObjectProposal(
        mask=mask_from_cells(h, w, cells),
        color=color,
        bbox=(r0, c0, r1, c1),
        area=area,
        centroid=(sum(rows) / area, sum(cols) / area),
        confidence=min(1.0, 0.5 + area / max(1, h * w)),
        attrs={
            "label": label,
            "bbox_area": bbox_area,
            "density": area / bbox_area,
            "height": r1 - r0,
            "width": c1 - c0,
            "connected": True,
        },
    )


class HandcraftedObjectProposer:
    def __init__(self, max_candidate_parses: int = 4) -> None:
        self.max_candidate_parses = max_candidate_parses

    def propose(self, grid: Grid) -> list[ObjectWorld]:
        h, w = len(grid), len(grid[0])
        background = infer_background_color(grid)
        seen: set[tuple[int, int]] = set()
        components: list[ObjectProposal] = []
        for r in range(h):
            for c in range(w):
                if (r, c) in seen or grid[r][c] == background:
                    continue
                components.append(_proposal_from_cells(grid, _component(grid, (r, c), seen), label="component"))
        color_groups: list[ObjectProposal] = []
        for color in sorted({value for row in grid for value in row if value != background}):
            cells = [(r, c) for r, row in enumerate(grid) for c, value in enumerate(row) if value == color]
            if cells:
                prop = _proposal_from_cells(grid, cells, label="color_group")
                color_groups.append(prop)
        all_cells = [(r, c) for r in range(h) for c in range(w)]
        whole = _proposal_from_cells(grid, all_cells, label="whole_grid")
        worlds = [
            ObjectWorld(components, background, 1.0, "components", "handcrafted"),
            ObjectWorld(color_groups, background, 0.8, "color_groups", "handcrafted"),
            ObjectWorld(components + color_groups, background, 0.7, "components_plus_colors", "handcrafted"),
            ObjectWorld([whole], background, 0.25, "whole_grid", "handcrafted"),
        ]
        return worlds[: self.max_candidate_parses]

