from __future__ import annotations

from itertools import product
from typing import Any

from flex_arc.analysis.proposal_recall import classify_task_family
from flex_arc.data.types import ArcTask, Grid
from flex_arc.edit_script.correspondence import infer_component_correspondences
from flex_arc.edit_script.invariants import summarize_invariants
from flex_arc.hypothesis.pair_delta_encoder import encode_pair_delta
from flex_arc.operators.library import extract_nonzero_bbox
from flex_arc.traces.inference import infer_background


def _colors(grid: Grid) -> set[int]:
    return {value for row in grid for value in row}


def _shape(grid: Grid) -> tuple[int, int]:
    return len(grid), len(grid[0])


def _changed_fraction(inp: Grid, out: Grid | None) -> float:
    if out is None or _shape(inp) != _shape(out):
        return 1.0
    changed = sum(int(inp[r][c] != out[r][c]) for r in range(len(inp)) for c in range(len(inp[0])))
    return changed / max(1, len(inp) * len(inp[0]))


def _consistent_color_mapping(inp: Grid, out: Grid | None) -> tuple[bool, int]:
    if out is None or _shape(inp) != _shape(out):
        return False, 0
    mapping: dict[int, int] = {}
    remap_count = 0
    for row_in, row_out in zip(inp, out):
        for src, dst in zip(row_in, row_out):
            existing = mapping.get(src)
            if existing is not None and existing != dst:
                return False, 0
            mapping[src] = dst
    for src, dst in mapping.items():
        if src != dst:
            remap_count += 1
    return True, remap_count


def _crop_comparison_features(input_grid: Grid, output_grid: Grid | None) -> dict[str, float | int]:
    background = infer_background(input_grid)
    cropped = extract_nonzero_bbox(input_grid, {"background": background})
    same_shape = int(output_grid is not None and _shape(cropped) == _shape(output_grid))
    exact = int(output_grid is not None and cropped == output_grid)
    mapping_ok, remap_count = _consistent_color_mapping(cropped, output_grid)
    palette_delta = len(_colors(cropped) ^ _colors(output_grid or cropped))
    return {
        "post_crop_same_shape": same_shape,
        "post_crop_exact": exact,
        "post_crop_changed_fraction": _changed_fraction(cropped, output_grid),
        "post_crop_palette_delta_size": palette_delta,
        "post_crop_consistent_color_map": int(mapping_ok),
        "post_crop_non_identity_color_map_size": remap_count,
    }


def infer_crop_then_recolor_mapping(input_grid: Grid, output_grid: Grid | None) -> dict[int, int] | None:
    if output_grid is None:
        return None
    background = infer_background(input_grid)
    cropped = extract_nonzero_bbox(input_grid, {"background": background})
    if _shape(cropped) != _shape(output_grid):
        return None
    mapping: dict[int, int] = {}
    for row_in, row_out in zip(cropped, output_grid):
        for src, dst in zip(row_in, row_out):
            existing = mapping.get(src)
            if existing is not None and existing != dst:
                return None
            mapping[src] = dst
    return mapping if any(src != dst for src, dst in mapping.items()) else None


def infer_recolor_then_crop_mapping(input_grid: Grid, output_grid: Grid | None) -> dict[int, int] | None:
    if output_grid is None:
        return None
    input_colors = sorted(_colors(input_grid))
    background = infer_background(input_grid)
    candidate_targets = sorted(_colors(output_grid) | {background})
    if len(input_colors) > 5 or len(candidate_targets) > 5:
        return None

    def apply_mapping(grid: Grid, mapping: dict[int, int]) -> Grid:
        return [[mapping.get(value, value) for value in row] for row in grid]

    for targets in product(candidate_targets, repeat=len(input_colors)):
        mapping = dict(zip(input_colors, targets))
        mapped = apply_mapping(input_grid, mapping)
        cropped = extract_nonzero_bbox(mapped, {"background": background})
        if cropped == output_grid and any(src != dst for src, dst in mapping.items()):
            return mapping
    return None


def build_pair_script_feature_row(
    task: ArcTask,
    pair_index: int,
    *,
    origin: str | None = None,
    task_family: str | None = None,
) -> dict[str, Any]:
    pair = task.train_pairs[pair_index]
    delta = encode_pair_delta(task, pair_index, pair)
    correspondences = infer_component_correspondences(pair.input, pair.output or pair.input)
    invariants = summarize_invariants(
        correspondences,
        input_component_count=delta.input_component_count,
        output_component_count=delta.output_component_count,
    )
    crop_features = _crop_comparison_features(pair.input, pair.output)
    crop_then_recolor_mapping = infer_crop_then_recolor_mapping(pair.input, pair.output)
    recolor_then_crop_mapping = infer_recolor_then_crop_mapping(pair.input, pair.output)
    return {
        "task_id": task.task_id,
        "pair_index": pair_index,
        "dataset": task.dataset,
        "split": task.split,
        "origin": origin or ("synthetic" if task.dataset.startswith("synthetic") else "arc"),
        "task_family": task_family or str(task.metadata.get("script_family") or classify_task_family(task)),
        "input_shape_h": delta.input_shape[0],
        "input_shape_w": delta.input_shape[1],
        "output_shape_h": delta.output_shape[0],
        "output_shape_w": delta.output_shape[1],
        "shape_delta_h": delta.shape_delta[0],
        "shape_delta_w": delta.shape_delta[1],
        "same_shape": int(delta.same_shape),
        "changed_fraction": float(delta.changed_fraction),
        "input_component_count": delta.input_component_count,
        "output_component_count": delta.output_component_count,
        "palette_in_size": len(delta.input_colors),
        "palette_out_size": len(delta.output_colors),
        "palette_delta_size": len(delta.added_colors) + len(delta.removed_colors),
        "translation_dr": int((delta.translation_hint or {}).get("dr", 0)),
        "translation_dc": int((delta.translation_hint or {}).get("dc", 0)),
        "tile_rows": int((delta.tile_hint or {}).get("rows", 0)),
        "tile_cols": int((delta.tile_hint or {}).get("cols", 0)),
        "crop_matches_bbox": int(bool(delta.crop_hint and delta.crop_hint.get("bbox_shape_matches_output"))),
        "matched_correspondence_count": int(invariants.get("matched_correspondence_count", 0)),
        "matched_input_fraction": float(invariants.get("matched_input_fraction", 0.0)),
        "matched_output_fraction": float(invariants.get("matched_output_fraction", 0.0)),
        "invariant_color_fraction": float(invariants.get("color_invariant_fraction", 0.0)),
        "invariant_area_fraction": float(invariants.get("area_invariant_fraction", 0.0)),
        "invariant_shape_fraction": float(invariants.get("shape_invariant_fraction", 0.0)),
        "invariant_position_fraction": float(invariants.get("position_invariant_fraction", 0.0)),
        "all_translation_equal": int(bool(invariants.get("all_translation_equal", False))),
        **crop_features,
        "crop_then_recolor_exact": int(crop_then_recolor_mapping is not None),
        "crop_then_recolor_mapping_size": len(crop_then_recolor_mapping or {}),
        "recolor_then_crop_exact": int(recolor_then_crop_mapping is not None),
        "recolor_then_crop_mapping_size": len(recolor_then_crop_mapping or {}),
        "crop_vs_recolor_crop_order_gap": int(crop_then_recolor_mapping is not None) - int(recolor_then_crop_mapping is not None),
        "input_grid": pair.input,
        "output_grid": pair.output,
        "pair_delta": delta.to_dict(),
        "correspondences": [item.to_dict() for item in correspondences],
        "invariants": invariants,
    }
