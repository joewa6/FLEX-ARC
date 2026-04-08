from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from flex_arc.data.types import ArcTask, Grid
from flex_arc.operators.execution import execute_trace
from flex_arc.operators.library import extract_nonzero_bbox
from flex_arc.traces.inference import (
    apply_selector,
    bbox_for_cells,
    component_cells,
    crop_bbox,
    expand_bbox,
    infer_background,
    selected_bbox,
)
from flex_arc.traces.types import TraceGraph, TraceNode


@dataclass(frozen=True)
class TraceCandidate:
    trace_id: str
    trace: TraceGraph
    schema_id: str
    prior_score: float = 0.0
    metadata: dict | None = None


def _shape(grid: Grid) -> tuple[int, int]:
    return len(grid), len(grid[0])


def infer_color_map(task: ArcTask) -> dict[int, int] | None:
    mapping: dict[int, int] = {}
    for pair in task.train_pairs:
        if pair.output is None or _shape(pair.input) != _shape(pair.output):
            return None
        for row_in, row_out in zip(pair.input, pair.output):
            for src, dst in zip(row_in, row_out):
                if src in mapping and mapping[src] != dst:
                    return None
                mapping[src] = dst
    return mapping


def infer_fill(task: ArcTask) -> tuple[tuple[int, int], int] | None:
    outputs = [pair.output for pair in task.train_pairs if pair.output is not None]
    if not outputs:
        return None
    colors = []
    shapes = []
    for grid in outputs:
        values = {value for row in grid for value in row}
        if len(values) != 1:
            return None
        colors.append(next(iter(values)))
        shapes.append(_shape(grid))
    if len(set(colors)) != 1 or len(set(shapes)) != 1:
        return None
    return shapes[0], colors[0]


def infer_crop_background(task: ArcTask) -> int | None:
    for background in range(10):
        if all(pair.output is not None and extract_nonzero_bbox(pair.input, {"background": background}) == pair.output for pair in task.train_pairs):
            return background
    return None


def infer_translate(task: ArcTask) -> tuple[int, int, int] | None:
    traces = infer_translate_traces(task)
    if traces:
        params = traces[0].trace.nodes[0].params
        return (int(params["dr"]), int(params["dc"]), int(params["fill"]))
    if all(pair.output is not None and pair.input == pair.output for pair in task.train_pairs):
        return (0, 0, infer_background(task.train_pairs[0].input))
    return None


def _trace_fits_task(task: ArcTask, trace: TraceGraph) -> bool:
    return all(pair.output is not None and execute_trace(pair.input, trace) == pair.output for pair in task.train_pairs)


def _changed_cells(pair_input: Grid, pair_output: Grid) -> list[tuple[int, int]]:
    if _shape(pair_input) != _shape(pair_output):
        return []
    return [(r, c) for r, row in enumerate(pair_input) for c, value in enumerate(row) if value != pair_output[r][c]]


def _relation_for_component(cells: list[tuple[int, int]], components: list[list[tuple[int, int]]]) -> str | None:
    if len(components) <= 1:
        return None
    bbox = bbox_for_cells(cells)
    bboxes = [bbox_for_cells(comp) for comp in components]
    if bbox[0] == min(item[0] for item in bboxes):
        return "top"
    if bbox[2] == max(item[2] for item in bboxes):
        return "bottom"
    if bbox[1] == min(item[1] for item in bboxes):
        return "left"
    if bbox[3] == max(item[3] for item in bboxes):
        return "right"
    return None


def _recolor_trace(source: int | None, target: int, selector: dict[str, Any], trace_id: str, prior: float, schema_id: str, metadata: dict[str, Any]) -> TraceCandidate:
    return TraceCandidate(
        trace_id,
        TraceGraph([TraceNode("n0", "recolor_mask", {"source": source, "target": target, "selector": selector})], score=prior),
        schema_id,
        prior,
        metadata,
    )


def infer_object_recolor_traces(task: ArcTask, schema_id: str = "object_recolor") -> list[TraceCandidate]:
    if any(pair.output is None or _shape(pair.input) != _shape(pair.output) for pair in task.train_pairs):
        return []
    changed_by_pair = [_changed_cells(pair.input, pair.output) for pair in task.train_pairs if pair.output is not None]
    if not changed_by_pair or any(not cells for cells in changed_by_pair):
        return []
    mappings_by_pair: list[set[tuple[int, int]]] = []
    for pair, changed in zip(task.train_pairs, changed_by_pair):
        assert pair.output is not None
        mappings_by_pair.append({(pair.input[r][c], pair.output[r][c]) for r, c in changed})
    common_mappings = set.intersection(*mappings_by_pair)
    if not common_mappings:
        return []
    proposals: dict[str, TraceCandidate] = {}
    first_pair = task.train_pairs[0]
    for source, target in sorted(common_mappings):
        first_changed = [(r, c) for r, c in changed_by_pair[0] if first_pair.input[r][c] == source and first_pair.output and first_pair.output[r][c] == target]
        if not first_changed:
            continue
        selector_candidates: list[tuple[dict[str, Any], float, str, dict[str, Any]]] = []
        selector_candidates.append(({"type": "color", "color": source}, 0.9, "recolor_color", {"ambiguity": "all_color"}))
        source_components = component_cells(first_pair.input, color=source)
        first_changed_set = set(first_changed)
        for comp in source_components:
            if set(comp) != first_changed_set:
                continue
            bbox = bbox_for_cells(comp)
            bbox_shape = [bbox[2] - bbox[0], bbox[3] - bbox[1]]
            selector_candidates.extend(
                [
                    ({"type": "component", "color": source, "area": len(comp)}, 0.82, "recolor_component_area", {"ambiguity": "area"}),
                    ({"type": "component", "color": source, "bbox_shape": bbox_shape}, 0.8, "recolor_component_bbox_shape", {"ambiguity": "bbox_shape"}),
                    ({"type": "bbox", "bbox": list(bbox)}, 0.74, "recolor_bbox", {"ambiguity": "fixed_bbox"}),
                ]
            )
            relation = _relation_for_component(comp, source_components)
            if relation:
                selector_candidates.append(
                    ({"type": "position", "color": source, "relation": relation}, 0.85, f"recolor_{relation}most_component", {"ambiguity": relation})
                )
        for selector, prior, trace_id, metadata in selector_candidates:
            trace_candidate = _recolor_trace(
                source,
                target,
                selector,
                trace_id,
                prior,
                schema_id,
                {
                    "inference_kind": trace_id,
                    "selector": selector,
                    "fit_train_pairs": len(task.train_pairs),
                    "changed_cell_count": sum(len(cells) for cells in changed_by_pair),
                    **metadata,
                },
            )
            if _trace_fits_task(task, trace_candidate.trace):
                proposals[repr((trace_candidate.trace.nodes[0].params, trace_id))] = trace_candidate
    return sorted(proposals.values(), key=lambda c: c.prior_score, reverse=True)


def infer_translate_traces(task: ArcTask, schema_id: str = "translate_like") -> list[TraceCandidate]:
    if any(pair.output is None or _shape(pair.input) != _shape(pair.output) for pair in task.train_pairs):
        return []
    first_pair = task.train_pairs[0]
    assert first_pair.output is not None
    background = infer_background(first_pair.input)
    input_components = component_cells(first_pair.input, background=background)
    output_components = component_cells(first_pair.output, background=background)
    proposals: dict[str, TraceCandidate] = {}
    for in_comp in input_components:
        in_color = first_pair.input[in_comp[0][0]][in_comp[0][1]]
        in_bbox = bbox_for_cells(in_comp)
        for out_comp in output_components:
            out_color = first_pair.output[out_comp[0][0]][out_comp[0][1]]
            if out_color != in_color or len(out_comp) != len(in_comp):
                continue
            out_bbox = bbox_for_cells(out_comp)
            dr, dc = out_bbox[0] - in_bbox[0], out_bbox[1] - in_bbox[1]
            if dr == 0 and dc == 0:
                continue
            selectors = [
                ({"type": "component", "area": len(in_comp), "background": background}, 0.82, "component_area_color_agnostic"),
                ({"type": "component", "color": in_color, "area": len(in_comp), "background": background}, 0.8, "component_color_area"),
            ]
            for selector, prior, ambiguity in selectors:
                trace = TraceGraph([TraceNode("n0", "translate_mask", {"selector": selector, "dr": dr, "dc": dc, "fill": background})], score=prior)
                if _trace_fits_task(task, trace):
                    proposals[repr((selector, dr, dc, background))] = TraceCandidate(
                        f"translate_mask_{dr}_{dc}",
                        trace,
                        schema_id,
                        prior,
                        {"inference_kind": "rigid_translate", "selector": selector, "fit_train_pairs": len(task.train_pairs), "ambiguity": ambiguity},
                    )
    return list(proposals.values())


def infer_crop_object_traces(task: ArcTask, schema_id: str = "crop_nonzero_bbox") -> list[TraceCandidate]:
    proposals: dict[str, TraceCandidate] = {}
    first_pair = task.train_pairs[0]
    backgrounds = sorted({infer_background(pair.input) for pair in task.train_pairs})
    for background in backgrounds:
        selectors: list[dict[str, Any]] = []
        for comp in component_cells(first_pair.input, background=background):
            color = first_pair.input[comp[0][0]][comp[0][1]]
            bbox = bbox_for_cells(comp)
            selectors.append({"type": "component", "area": len(comp), "background": background})
            selectors.append({"type": "component", "bbox_shape": [bbox[2] - bbox[0], bbox[3] - bbox[1]], "background": background})
            selectors.append({"type": "component", "color": color, "area": len(comp), "background": background})
            selectors.append({"type": "component", "color": color, "bbox_shape": [bbox[2] - bbox[0], bbox[3] - bbox[1]], "background": background})
        for color in sorted(value for value in {v for row in first_pair.input for v in row} if value != background):
            selectors.append({"type": "color", "color": color})
        for selector in selectors:
            for margin in (0, 1):
                trace = TraceGraph([TraceNode("n0", "crop_object_bbox", {"selector": selector, "margin": margin, "background": background})], score=0.75)
                if _trace_fits_task(task, trace):
                    proposals[repr((selector, margin, background))] = TraceCandidate(
                        f"crop_object_bbox_m{margin}",
                        trace,
                        schema_id,
                        0.75,
                        {"inference_kind": "crop_object_bbox", "selector": selector, "margin": margin, "fit_train_pairs": len(task.train_pairs)},
                    )
    return list(proposals.values())


def _tile_candidate_for_source(task: ArcTask, source_name: str, source_bbox: list[int] | None) -> TraceCandidate | None:
    first_input = task.train_pairs[0].input
    source = crop_bbox(first_input, tuple(source_bbox)) if source_bbox is not None else first_input
    if not source or not source[0]:
        return None
    first_output = task.train_pairs[0].output
    if first_output is None:
        return None
    out_h, out_w = _shape(first_output)
    src_h, src_w = _shape(source)
    if out_h % src_h != 0 or out_w % src_w != 0:
        return None
    rows, cols = out_h // src_h, out_w // src_w
    trace = TraceGraph([TraceNode("n0", "tile_pattern", {"source_bbox": source_bbox, "rows": rows, "cols": cols})], score=0.7)
    if not _trace_fits_task(task, trace):
        return None
    return TraceCandidate(
        f"tile_pattern_{source_name}_{rows}x{cols}",
        trace,
        "pattern_fill",
        0.7,
        {"inference_kind": "tile_pattern", "source": source_name, "source_bbox": source_bbox, "fit_train_pairs": len(task.train_pairs)},
    )


def infer_tile_pattern_traces(task: ArcTask, schema_id: str = "pattern_fill") -> list[TraceCandidate]:
    candidates: list[TraceCandidate] = []
    whole = _tile_candidate_for_source(task, "whole", None)
    if whole:
        candidates.append(TraceCandidate(whole.trace_id, whole.trace, schema_id, whole.prior_score, whole.metadata))
    first_input = task.train_pairs[0].input
    background = infer_background(first_input)
    non_bg = [(r, c) for r, row in enumerate(first_input) for c, value in enumerate(row) if value != background]
    if non_bg:
        bbox = list(bbox_for_cells(non_bg))
        candidate = _tile_candidate_for_source(task, "non_background_bbox", bbox)
        if candidate:
            candidates.append(TraceCandidate(candidate.trace_id, candidate.trace, schema_id, candidate.prior_score, candidate.metadata))
    components = component_cells(first_input, background=background)
    if components:
        largest = max(components, key=len)
        candidate = _tile_candidate_for_source(task, "largest_component", list(bbox_for_cells(largest)))
        if candidate:
            candidates.append(TraceCandidate(candidate.trace_id, candidate.trace, schema_id, candidate.prior_score, candidate.metadata))
    return candidates


def make_trace_candidates(task: ArcTask, schema_id: str) -> list[TraceCandidate]:
    base_schema_id = schema_id.split(":", 1)[0]
    candidates: list[TraceCandidate] = []
    if base_schema_id in {"identity", "nearest_neighbor_retrieval"}:
        candidates.append(TraceCandidate("copy", TraceGraph([TraceNode("n0", "copy", {})], score=0.2), schema_id, 0.2))
    if base_schema_id in {"consistent_color_map", "object_recolor"}:
        mapping = infer_color_map(task)
        if mapping is not None:
            candidates.append(
                TraceCandidate(
                    "color_map",
                    TraceGraph([TraceNode("n0", "color_map", {"mapping": mapping})], score=0.8),
                    schema_id,
                    0.8,
                    {"mapping_size": len(mapping)},
                )
            )
        if base_schema_id == "object_recolor":
            candidates.extend(infer_object_recolor_traces(task, schema_id))
    if base_schema_id == "crop_nonzero_bbox":
        background = infer_crop_background(task)
        if background is not None:
            candidates.append(
                TraceCandidate(
                    f"crop_nonzero_bbox_bg_{background}",
                    TraceGraph([TraceNode("n0", "extract_nonzero_bbox", {"background": background})], score=0.8),
                    schema_id,
                    0.8,
                    {"background": background},
                )
            )
        candidates.extend(infer_crop_object_traces(task, schema_id))
    if base_schema_id == "mode_fill":
        fill = infer_fill(task)
        if fill is not None:
            shape, color = fill
            candidates.append(
                TraceCandidate(
                    f"fill_{shape[0]}x{shape[1]}_{color}",
                    TraceGraph([TraceNode("n0", "resize_fill", {"height": shape[0], "width": shape[1], "value": color})], score=0.7),
                    schema_id,
                    0.7,
                    {"shape": shape, "color": color},
                )
            )
    if base_schema_id == "translate_like":
        candidates.extend(infer_translate_traces(task, schema_id))
    if base_schema_id in {"pattern_fill", "tile_pattern"}:
        candidates.extend(infer_tile_pattern_traces(task, schema_id))
    # Always include an explicit fallback for every schema so search has a comparable candidate.
    if not candidates:
        candidates.append(TraceCandidate(f"{schema_id}_fallback_copy", TraceGraph([TraceNode("n0", "copy", {})], score=0.0), schema_id, 0.0))
    return candidates


def trace_embedding(task: ArcTask, trace: TraceGraph) -> list[float]:
    ops = Counter(node.operator for node in trace.nodes)
    return [
        float(len(task.train_pairs)),
        float(len(trace.nodes)),
        float(ops.get("copy", 0)),
        float(ops.get("color_map", 0)),
        float(ops.get("extract_nonzero_bbox", 0)),
        float(ops.get("resize_fill", 0)),
        float(ops.get("translate", 0)),
        float(ops.get("recolor_mask", 0)),
        float(ops.get("translate_mask", 0)),
        float(ops.get("crop_object_bbox", 0)),
        float(ops.get("tile_pattern", 0)),
        float(ops.get("mask_tile_pattern", 0)),
    ]
