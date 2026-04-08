from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from flex_arc.data.types import ArcTask
from flex_arc.operators.execution import execute_trace
from flex_arc.proposer.base import ProposedTrace
from flex_arc.schema.types import SchemaTemplate
from flex_arc.traces.factory import TraceCandidate, make_trace_candidates
from flex_arc.traces.inference import bbox_for_cells, component_cells, crop_bbox, infer_background
from flex_arc.traces.types import TraceGraph, TraceNode


def _trace_fits_task(task: ArcTask, trace: TraceGraph) -> bool:
    return all(pair.output is not None and execute_trace(pair.input, trace) == pair.output for pair in task.train_pairs)


def _shape(grid: list[list[int]]) -> tuple[int, int]:
    return len(grid), len(grid[0])


def _colors(grid: list[list[int]]) -> set[int]:
    return {value for row in grid for value in row}


def _is_constant_grid(grid: list[list[int]]) -> bool:
    return len({value for row in grid for value in row}) == 1


def _candidate_from_trace(
    task: ArcTask,
    parse_summary: dict[str, Any],
    schema_id: str,
    trace: TraceCandidate,
    *,
    source: str = "symbolic",
) -> ProposedTrace:
    return ProposedTrace(
        candidate_id=f"{task.task_id}:{parse_summary['parse_id']}:{schema_id}:{trace.trace_id}",
        parse_id=parse_summary["parse_id"],
        schema_id=schema_id,
        trace_graph=trace.trace,
        source=source,
        proposal_score=trace.prior_score,
        metadata={"trace_id": trace.trace_id, **(trace.metadata or {})},
    )


def _infer_reflect_rotate(task: ArcTask, schema_id: str) -> list[TraceCandidate]:
    candidates: list[TraceCandidate] = []
    for axis in ("horizontal", "vertical"):
        trace = TraceGraph([TraceNode("n0", "reflect", {"axis": axis})], score=0.7)
        if _trace_fits_task(task, trace):
            candidates.append(
                TraceCandidate(
                    f"reflect_{axis}",
                    trace,
                    schema_id,
                    0.7,
                    {"inference_kind": "whole_frame_reflect", "axis": axis},
                )
            )
    for k in (1, 2, 3):
        trace = TraceGraph([TraceNode("n0", "rotate", {"k": k})], score=0.7)
        if _trace_fits_task(task, trace):
            candidates.append(
                TraceCandidate(
                    f"rotate_{k}",
                    trace,
                    schema_id,
                    0.7,
                    {"inference_kind": "whole_frame_rotate", "k": k},
                )
            )
    return candidates


def _infer_delete_or_isolate(task: ArcTask, schema_id: str) -> list[TraceCandidate]:
    candidates: list[TraceCandidate] = []
    colors = sorted({value for pair in task.train_pairs for row in pair.input for value in row})
    if not colors:
        return candidates
    background = infer_background(task.train_pairs[0].input)
    for color in colors:
        trace = TraceGraph([TraceNode("n0", "delete_color", {"color": color, "fill": background})], score=0.65)
        if _trace_fits_task(task, trace):
            candidates.append(
                TraceCandidate(
                    f"delete_color_{color}",
                    trace,
                    schema_id,
                    0.65,
                    {"inference_kind": "delete_color", "color": color, "fill": background},
                )
            )
    for keep in colors:
        mapping = {color: (keep if color == keep else background) for color in colors}
        trace = TraceGraph([TraceNode("n0", "color_map", {"mapping": mapping})], score=0.62)
        if _trace_fits_task(task, trace):
            candidates.append(
                TraceCandidate(
                    f"isolate_color_{keep}",
                    trace,
                    schema_id,
                    0.62,
                    {"inference_kind": "isolate_color", "color": keep, "fill": background},
                )
            )
    return candidates


def _first_pair_color_candidates(task: ArcTask, schema_id: str) -> list[TraceCandidate]:
    pair = task.train_pairs[0]
    if pair.output is None or len(pair.input) != len(pair.output) or len(pair.input[0]) != len(pair.output[0]):
        return []
    mapping: dict[int, int] = {}
    valid_map = True
    for row_in, row_out in zip(pair.input, pair.output):
        for src, dst in zip(row_in, row_out):
            if src in mapping and mapping[src] != dst:
                valid_map = False
                break
            mapping[src] = dst
        if not valid_map:
            break
    candidates: list[TraceCandidate] = []
    if valid_map and any(src != dst for src, dst in mapping.items()):
        candidates.append(
            TraceCandidate(
                "first_pair_color_map",
                TraceGraph([TraceNode("n0", "color_map", {"mapping": mapping})], score=0.45),
                schema_id,
                0.45,
                {"inference_kind": "first_pair_color_map", "mapping_size": len(mapping), "special_case": True},
            )
        )
    changed = [(r, c) for r, row in enumerate(pair.input) for c, value in enumerate(row) if value != pair.output[r][c]]
    grouped: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for r, c in changed:
        grouped.setdefault((pair.input[r][c], pair.output[r][c]), []).append((r, c))
    for (source, target), cells in grouped.items():
        candidates.append(
            TraceCandidate(
                f"first_pair_recolor_{source}_to_{target}",
                TraceGraph([TraceNode("n0", "recolor_mask", {"source": source, "target": target, "selector": {"type": "color", "color": source}})], score=0.42),
                schema_id,
                0.42,
                {"inference_kind": "first_pair_recolor", "changed_cell_count": len(cells), "special_case": True},
            )
        )
    if len(grouped) > 1:
        nodes = []
        for idx, ((source, target), cells) in enumerate(sorted(grouped.items())):
            nodes.append(
                TraceNode(
                    f"n{idx}",
                    "recolor_mask",
                    {"source": source, "target": target, "selector": {"type": "color", "color": source}},
                )
            )
        trace = TraceGraph(nodes, score=0.5)
        if _trace_fits_task(task, trace):
            candidates.append(
                TraceCandidate(
                    "multi_color_recolor",
                    trace,
                    schema_id,
                    0.5,
                    {"inference_kind": "multi_color_recolor", "mapping_count": len(grouped)},
                )
            )
    return candidates


def _first_pair_crop_candidates(task: ArcTask, schema_id: str) -> list[TraceCandidate]:
    pair = task.train_pairs[0]
    candidates: list[TraceCandidate] = []
    for background in sorted({infer_background(pair.input), 0}):
        candidates.append(
            TraceCandidate(
                f"candidate_crop_nonzero_bg_{background}",
                TraceGraph([TraceNode("n0", "extract_nonzero_bbox", {"background": background})], score=0.4),
                schema_id,
                0.4,
                {"inference_kind": "candidate_crop_nonzero_bbox", "background": background},
            )
        )
    background = infer_background(pair.input)
    for comp in sorted(component_cells(pair.input, background=background), key=len, reverse=True)[:4]:
        color = pair.input[comp[0][0]][comp[0][1]]
        bbox = bbox_for_cells(comp)
        candidates.append(
            TraceCandidate(
                f"candidate_crop_component_{color}_{len(comp)}",
                TraceGraph(
                    [
                        TraceNode(
                            "n0",
                            "crop_object_bbox",
                            {"selector": {"type": "component", "color": color, "area": len(comp), "background": background}, "margin": 0, "background": background},
                        )
                    ],
                    score=0.38,
                ),
                schema_id,
                0.38,
                {"inference_kind": "candidate_crop_component", "color": color, "area": len(comp), "bbox": list(bbox)},
            )
        )
    if pair.output is not None:
        out_h, out_w = _shape(pair.output)
        in_h, in_w = _shape(pair.input)
        bboxes: list[tuple[int, int, int, int]] = []
        anchors = []
        non_background = [(r, c) for r, row in enumerate(pair.input) for c, value in enumerate(row) if value != background]
        if non_background:
            anchors.append(bbox_for_cells(non_background))
        anchors.extend(bbox_for_cells(comp) for comp in sorted(component_cells(pair.input, background=background), key=len, reverse=True)[:6])
        for anchor in anchors:
            ar0, ac0, ar1, ac1 = anchor
            anchor_points = [
                (ar0, ac0),
                (ar1 - out_h, ac1 - out_w),
                ((ar0 + ar1 - out_h) // 2, (ac0 + ac1 - out_w) // 2),
            ]
            for r0, c0 in anchor_points:
                r0 = max(0, min(r0, in_h - out_h))
                c0 = max(0, min(c0, in_w - out_w))
                bbox = (r0, c0, r0 + out_h, c0 + out_w)
                if bbox not in bboxes and bbox[2] <= in_h and bbox[3] <= in_w:
                    bboxes.append(bbox)
        for bbox in bboxes[:12]:
            candidates.append(
                TraceCandidate(
                    f"candidate_crop_bbox_{bbox[0]}_{bbox[1]}_{bbox[2]}_{bbox[3]}",
                    TraceGraph([TraceNode("n0", "crop_bbox", {"bbox": list(bbox)})], score=0.42),
                    schema_id,
                    0.42,
                    {"inference_kind": "candidate_crop_bbox_output_shape", "bbox": list(bbox), "special_case": True},
                )
            )
    return candidates


def _first_pair_fill_candidates(task: ArcTask, schema_id: str) -> list[TraceCandidate]:
    pair = task.train_pairs[0]
    if pair.output is None or not _is_constant_grid(pair.output):
        return []
    value = pair.output[0][0]
    height, width = _shape(pair.output)
    trace = TraceGraph([TraceNode("n0", "resize_fill", {"height": height, "width": width, "value": value})], score=0.48)
    return [
        TraceCandidate(
            f"candidate_resize_fill_{height}x{width}_{value}",
            trace,
            schema_id,
            0.48,
            {"inference_kind": "first_pair_resize_fill", "shape": [height, width], "color": value, "special_case": True},
        )
    ]


def _tile_sources_for_first_pair(task: ArcTask) -> list[tuple[str, list[int] | None, list[list[int]]]]:
    grid = task.train_pairs[0].input
    background = infer_background(grid)
    sources: list[tuple[str, list[int] | None, list[list[int]]]] = [("whole", None, grid)]
    non_background = [(r, c) for r, row in enumerate(grid) for c, value in enumerate(row) if value != background]
    if non_background:
        bbox = list(bbox_for_cells(non_background))
        sources.append(("non_background_bbox", bbox, crop_bbox(grid, tuple(bbox))))
    for idx, comp in enumerate(sorted(component_cells(grid, background=background), key=len, reverse=True)[:4]):
        bbox = list(bbox_for_cells(comp))
        sources.append((f"component_{idx}", bbox, crop_bbox(grid, tuple(bbox))))
    return sources


def _first_pair_tile_candidates(task: ArcTask, schema_id: str) -> list[TraceCandidate]:
    pair = task.train_pairs[0]
    if pair.output is None:
        return []
    out_h, out_w = _shape(pair.output)
    candidates: list[TraceCandidate] = []
    for source_name, source_bbox, motif in _tile_sources_for_first_pair(task):
        if not motif or not motif[0]:
            continue
        src_h, src_w = _shape(motif)
        if out_h % src_h != 0 or out_w % src_w != 0:
            continue
        rows, cols = out_h // src_h, out_w // src_w
        if rows == 1 and cols == 1:
            continue
        trace = TraceGraph([TraceNode("n0", "tile_pattern", {"source_bbox": source_bbox, "rows": rows, "cols": cols})], score=0.5)
        if execute_trace(pair.input, trace) == pair.output:
            exact = _trace_fits_task(task, trace)
            candidates.append(
                TraceCandidate(
                    f"candidate_tile_{source_name}_{rows}x{cols}",
                    trace,
                    schema_id,
                    0.68 if exact else 0.5,
                    {
                        "inference_kind": "first_pair_tile_pattern",
                        "source": source_name,
                        "source_bbox": source_bbox,
                        "rows": rows,
                        "cols": cols,
                        "special_case": not exact,
                    },
                )
            )
        for background in sorted({infer_background(pair.input), 0}):
            mask_trace = TraceGraph([TraceNode("n0", "mask_tile_pattern", {"source_bbox": source_bbox, "background": background})], score=0.52)
            if _shape(execute_trace(pair.input, mask_trace)) != _shape(pair.output):
                continue
            if execute_trace(pair.input, mask_trace) != pair.output:
                continue
            exact = _trace_fits_task(task, mask_trace)
            candidates.append(
                TraceCandidate(
                    f"candidate_mask_tile_{source_name}_bg_{background}",
                    mask_trace,
                    schema_id,
                    0.74 if exact else 0.52,
                    {"inference_kind": "mask_tile_pattern", "source": source_name, "source_bbox": source_bbox, "background": background, "special_case": not exact},
                )
            )
    return candidates


def _generic_translate_candidates(task: ArcTask, schema_id: str) -> list[TraceCandidate]:
    pair = task.train_pairs[0]
    if pair.output is None or _shape(pair.input) != _shape(pair.output):
        return []
    background = infer_background(pair.input)
    candidates: list[TraceCandidate] = []
    for dr in range(-3, 4):
        for dc in range(-3, 4):
            if dr == 0 and dc == 0:
                continue
            trace = TraceGraph([TraceNode("n0", "translate", {"dr": dr, "dc": dc, "fill": background})], score=0.34)
            exact = _trace_fits_task(task, trace)
            candidates.append(
                TraceCandidate(
                    f"candidate_translate_grid_{dr}_{dc}",
                    trace,
                    schema_id,
                    0.62 if exact else 0.34,
                    {"inference_kind": "grid_translate", "dr": dr, "dc": dc, "fill": background, "special_case": not exact},
                )
            )
    input_components = sorted(component_cells(pair.input, background=background), key=len, reverse=True)[:6]
    output_components = sorted(component_cells(pair.output, background=background), key=len, reverse=True)[:8]
    for in_comp in input_components:
        in_color = pair.input[in_comp[0][0]][in_comp[0][1]]
        in_bbox = bbox_for_cells(in_comp)
        for out_comp in output_components:
            out_color = pair.output[out_comp[0][0]][out_comp[0][1]]
            if out_color != in_color or len(out_comp) != len(in_comp):
                continue
            out_bbox = bbox_for_cells(out_comp)
            dr, dc = out_bbox[0] - in_bbox[0], out_bbox[1] - in_bbox[1]
            if dr == 0 and dc == 0 or abs(dr) > 6 or abs(dc) > 6:
                continue
            selector = {"type": "component", "color": in_color, "area": len(in_comp), "background": background}
            trace = TraceGraph([TraceNode("n0", "translate_mask", {"selector": selector, "dr": dr, "dc": dc, "fill": background})], score=0.45)
            exact = _trace_fits_task(task, trace)
            candidates.append(
                TraceCandidate(
                    f"candidate_translate_component_{in_color}_{len(in_comp)}_{dr}_{dc}",
                    trace,
                    schema_id,
                    0.7 if exact else 0.45,
                    {"inference_kind": "component_translate", "selector": selector, "dr": dr, "dc": dc, "fill": background, "special_case": not exact},
                )
            )
    return sorted(candidates, key=lambda item: item.prior_score, reverse=True)


def _generic_reflect_rotate(schema_id: str) -> list[TraceCandidate]:
    return [
        TraceCandidate("candidate_reflect_horizontal", TraceGraph([TraceNode("n0", "reflect", {"axis": "horizontal"})], score=0.35), schema_id, 0.35),
        TraceCandidate("candidate_reflect_vertical", TraceGraph([TraceNode("n0", "reflect", {"axis": "vertical"})], score=0.35), schema_id, 0.35),
        TraceCandidate("candidate_rotate_1", TraceGraph([TraceNode("n0", "rotate", {"k": 1})], score=0.35), schema_id, 0.35),
        TraceCandidate("candidate_rotate_2", TraceGraph([TraceNode("n0", "rotate", {"k": 2})], score=0.35), schema_id, 0.35),
        TraceCandidate("candidate_rotate_3", TraceGraph([TraceNode("n0", "rotate", {"k": 3})], score=0.35), schema_id, 0.35),
    ]


def _generic_delete_or_isolate(task: ArcTask, schema_id: str) -> list[TraceCandidate]:
    colors = sorted({value for row in task.train_pairs[0].input for value in row})
    background = infer_background(task.train_pairs[0].input)
    first_output = task.train_pairs[0].output
    if first_output is None:
        return []
    output_colors = _colors(first_output)
    if not output_colors < set(colors):
        return []
    candidates: list[TraceCandidate] = []
    for color in colors[:8]:
        candidates.append(
            TraceCandidate(
                f"candidate_delete_color_{color}",
                TraceGraph([TraceNode("n0", "delete_color", {"color": color, "fill": background})], score=0.35),
                schema_id,
                0.35,
                {"inference_kind": "candidate_delete_color", "color": color, "fill": background},
            )
        )
    for keep in sorted(output_colors):
        mapping = {color: (color if color == keep else background) for color in colors}
        trace = TraceGraph([TraceNode("n0", "color_map", {"mapping": mapping})], score=0.36)
        candidates.append(
            TraceCandidate(
                f"candidate_isolate_color_{keep}",
                trace,
                schema_id,
                0.36,
                {"inference_kind": "candidate_isolate_color", "color": keep, "fill": background, "special_case": not _trace_fits_task(task, trace)},
            )
        )
    return candidates


def _schema_trace_cap(base_schema_id: str, default_cap: int) -> int:
    if base_schema_id == "reflect_rotate":
        return min(default_cap, 8)
    if base_schema_id in {"object_delete", "object_isolate"}:
        return min(default_cap, 8)
    if base_schema_id in {"translate_like", "crop_nonzero_bbox", "pattern_fill", "mode_fill"}:
        return max(default_cap, 20)
    return default_cap


@dataclass
class DSLProgramProposer:
    max_candidates_per_schema: int = 16
    max_total_candidates: int = 80
    allow_fallback: bool = False

    def propose(
        self,
        *,
        task: ArcTask,
        parse_summary: dict[str, Any],
        schema_hints: list[tuple[SchemaTemplate, float]],
    ) -> list[ProposedTrace]:
        proposals: list[ProposedTrace] = []
        seen: set[str] = set()
        for schema, schema_score in schema_hints:
            base_schema_id = schema.schema_id.split(":", 1)[0]
            traces = [
                trace
                for trace in make_trace_candidates(task, schema.schema_id)
                if self.allow_fallback or ("fallback" not in trace.trace_id and trace.trace_id != "copy")
            ]
            if base_schema_id == "reflect_rotate":
                traces.extend(_infer_reflect_rotate(task, schema.schema_id))
                traces.extend(_generic_reflect_rotate(schema.schema_id))
            if base_schema_id in {"object_delete", "object_isolate"}:
                traces.extend(_infer_delete_or_isolate(task, schema.schema_id))
                traces.extend(_generic_delete_or_isolate(task, schema.schema_id))
            if base_schema_id in {"consistent_color_map", "object_recolor"}:
                traces.extend(_first_pair_color_candidates(task, schema.schema_id))
            if base_schema_id == "crop_nonzero_bbox":
                traces.extend(_first_pair_crop_candidates(task, schema.schema_id))
            if base_schema_id == "mode_fill":
                traces.extend(_first_pair_fill_candidates(task, schema.schema_id))
            if base_schema_id == "pattern_fill":
                traces.extend(_first_pair_tile_candidates(task, schema.schema_id))
            if base_schema_id == "translate_like":
                traces.extend(_generic_translate_candidates(task, schema.schema_id))
            cap = _schema_trace_cap(base_schema_id, self.max_candidates_per_schema)
            traces = sorted(traces, key=lambda item: item.prior_score, reverse=True)[:cap]
            for trace in traces:
                signature = repr((parse_summary["parse_id"], schema.schema_id, trace.trace_id, [(n.operator, n.params) for n in trace.trace.nodes]))
                if signature in seen:
                    continue
                seen.add(signature)
                proposal = _candidate_from_trace(task, parse_summary, schema.schema_id, trace)
                proposal = ProposedTrace(
                    proposal.candidate_id,
                    proposal.parse_id,
                    proposal.schema_id,
                    proposal.trace_graph,
                    proposal.source,
                    proposal.proposal_score + 0.05 * schema_score,
                    {**proposal.metadata, "schema_score": schema_score},
                )
                proposals.append(proposal)
                if len(proposals) >= self.max_total_candidates:
                    return proposals
        return proposals
