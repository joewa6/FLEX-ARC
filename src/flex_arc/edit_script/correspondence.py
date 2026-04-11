from __future__ import annotations

from typing import Any

from flex_arc.data.types import Grid
from flex_arc.edit_script.types import ComponentCorrespondence
from flex_arc.traces.inference import bbox_for_cells, component_cells, infer_background


def _component_summaries(grid: Grid) -> list[dict[str, Any]]:
    background = infer_background(grid)
    summaries: list[dict[str, Any]] = []
    for idx, cells in enumerate(component_cells(grid, background=background)):
        bbox = bbox_for_cells(cells)
        min_r, min_c, max_r, max_c = bbox
        color = int(grid[cells[0][0]][cells[0][1]])
        rel_cells = sorted((r - min_r, c - min_c) for r, c in cells)
        summaries.append(
            {
                "index": idx,
                "color": color,
                "area": len(cells),
                "bbox": [int(x) for x in bbox],
                "bbox_shape": [int(max_r - min_r), int(max_c - min_c)],
                "center": ((min_r + max_r - 1) / 2.0, (min_c + max_c - 1) / 2.0),
                "shape_signature": tuple(rel_cells),
            }
        )
    return summaries


def _score_match(inp: dict[str, Any], out: dict[str, Any]) -> float:
    score = 0.0
    if inp["shape_signature"] == out["shape_signature"]:
        score += 2.0
    if inp["area"] == out["area"]:
        score += 1.0
    if inp["color"] == out["color"]:
        score += 0.5
    score -= 0.1 * abs(inp["center"][0] - out["center"][0])
    score -= 0.1 * abs(inp["center"][1] - out["center"][1])
    return score


def infer_component_correspondences(input_grid: Grid, output_grid: Grid) -> list[ComponentCorrespondence]:
    input_components = _component_summaries(input_grid)
    output_components = _component_summaries(output_grid)
    scored_pairs: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    for inp in input_components:
        for out in output_components:
            score = _score_match(inp, out)
            if score >= 1.0:
                scored_pairs.append((score, inp, out))
    matches: list[ComponentCorrespondence] = []
    used_inputs: set[int] = set()
    used_outputs: set[int] = set()
    for score, inp, out in sorted(scored_pairs, key=lambda item: item[0], reverse=True):
        if inp["index"] in used_inputs or out["index"] in used_outputs:
            continue
        used_inputs.add(inp["index"])
        used_outputs.add(out["index"])
        translation = {
            "dr": int(out["bbox"][0] - inp["bbox"][0]),
            "dc": int(out["bbox"][1] - inp["bbox"][1]),
        }
        matches.append(
            ComponentCorrespondence(
                input_index=int(inp["index"]),
                output_index=int(out["index"]),
                score=float(score),
                input_color=int(inp["color"]),
                output_color=int(out["color"]),
                input_area=int(inp["area"]),
                output_area=int(out["area"]),
                input_bbox=list(inp["bbox"]),
                output_bbox=list(out["bbox"]),
                translation=translation,
                shape_equal=bool(inp["shape_signature"] == out["shape_signature"]),
                area_equal=bool(inp["area"] == out["area"]),
                color_equal=bool(inp["color"] == out["color"]),
            )
        )
    return matches
