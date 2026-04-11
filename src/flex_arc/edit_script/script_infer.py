from __future__ import annotations

from dataclasses import replace
from typing import Any

from flex_arc.data.types import ArcPair, ArcTask, Grid
from flex_arc.edit_script.correspondence import infer_component_correspondences
from flex_arc.edit_script.invariants import summarize_invariants
from flex_arc.edit_script.primitive_edits import canonical_edit_name, next_edit_label, script_signature
from flex_arc.edit_script.types import PairEditScript, PrimitiveEdit
from flex_arc.hypothesis.pair_delta_encoder import encode_pair_delta
from flex_arc.operators.execution import execute_trace
from flex_arc.traces.factory import make_trace_candidates
from flex_arc.traces.inference import infer_background
from flex_arc.traces.types import TraceGraph, TraceNode

SCHEMA_IDS = [
    "identity",
    "consistent_color_map",
    "object_recolor",
    "crop_nonzero_bbox",
    "translate_like",
    "pattern_fill",
    "mode_fill",
]


def _single_pair_task(task_id: str, pair_index: int, input_grid: Grid, output_grid: Grid) -> ArcTask:
    pair = ArcPair(input=input_grid, output=output_grid)
    return ArcTask(
        task_id=f"{task_id}__pair_{pair_index}",
        dataset="pair_script",
        split="train",
        train_pairs=[pair],
        test_pairs=[pair],
    )


def _trace_signature(trace: TraceGraph) -> str:
    return repr([(node.operator, tuple(sorted(node.params.items()))) for node in trace.nodes])


def _make_exact_candidates(task: ArcTask) -> list[tuple[TraceGraph, float, str]]:
    input_grid = task.train_pairs[0].input
    output_grid = task.train_pairs[0].output
    assert output_grid is not None
    dedup: dict[str, tuple[TraceGraph, float, str]] = {}
    for schema_id in SCHEMA_IDS:
        for candidate in make_trace_candidates(task, schema_id):
            if execute_trace(input_grid, candidate.trace) != output_grid:
                continue
            signature = _trace_signature(candidate.trace)
            existing = dedup.get(signature)
            row = (candidate.trace, float(candidate.prior_score), f"schema:{schema_id}")
            if existing is None or row[1] > existing[1]:
                dedup[signature] = row
    background = infer_background(input_grid)
    colors = sorted({value for row in input_grid for value in row if value != background})
    for color in colors:
        trace = TraceGraph([TraceNode("n0", "delete_color", {"color": color, "fill": background})], score=0.65)
        if execute_trace(input_grid, trace) == output_grid:
            dedup.setdefault(_trace_signature(trace), (trace, 0.65, "manual:delete"))
    for axis in ("horizontal", "vertical"):
        trace = TraceGraph([TraceNode("n0", "reflect", {"axis": axis})], score=0.6)
        if execute_trace(input_grid, trace) == output_grid:
            dedup.setdefault(_trace_signature(trace), (trace, 0.6, "manual:reflect"))
    for k in (1, 2, 3):
        trace = TraceGraph([TraceNode("n0", "rotate", {"k": k})], score=0.6)
        if execute_trace(input_grid, trace) == output_grid:
            dedup.setdefault(_trace_signature(trace), (trace, 0.6, "manual:rotate"))
    return list(dedup.values())


def _first_step_proposals(input_grid: Grid) -> list[tuple[TraceGraph, float, str]]:
    background = infer_background(input_grid)
    proposals: list[tuple[TraceGraph, float, str]] = [
        (TraceGraph([TraceNode("n0", "extract_nonzero_bbox", {"background": background})], score=0.75), 0.75, "proposal:crop"),
    ]
    colors = sorted({value for row in input_grid for value in row if value != background})
    for color in colors:
        proposals.append((TraceGraph([TraceNode("n0", "delete_color", {"color": color, "fill": background})], score=0.6), 0.6, "proposal:delete"))
    return proposals


def _combine(first: TraceGraph, second: TraceGraph) -> TraceGraph:
    nodes: list[TraceNode] = []
    for idx, node in enumerate(first.nodes + second.nodes):
        nodes.append(TraceNode(f"n{idx}", node.operator, dict(node.params)))
    return TraceGraph(nodes=nodes, score=float(first.score + second.score))


def _candidate_bonus(trace: TraceGraph, delta) -> float:
    operators = [node.operator for node in trace.nodes]
    bonus = 0.0
    if delta.crop_hint and delta.crop_hint.get("bbox_shape_matches_output"):
        if any(op in {"extract_nonzero_bbox", "crop_bbox", "crop_object_bbox"} for op in operators):
            bonus += 1.0
        if any(op in {"fill", "resize_fill"} for op in operators):
            bonus -= 1.0
    if delta.translation_hint and (delta.translation_hint.get("dr") or delta.translation_hint.get("dc")):
        if any(op in {"translate", "translate_mask"} for op in operators):
            bonus += 0.7
    if delta.tile_hint:
        if any(op in {"tile", "tile_pattern", "mask_tile_pattern"} for op in operators):
            bonus += 0.7
    if any(op in {"recolor", "recolor_mask", "color_map"} for op in operators):
        bonus += 0.2
    return bonus


def _best_candidate(candidates: list[tuple[TraceGraph, float, str]], delta) -> tuple[TraceGraph, float, str] | None:
    if not candidates:
        return None
    return sorted(
        candidates,
        key=lambda item: (-_candidate_bonus(item[0], delta), len(item[0].nodes), -item[1], _trace_signature(item[0])),
    )[0]


def _trace_to_edits(trace: TraceGraph) -> list[PrimitiveEdit]:
    return [PrimitiveEdit(edit=canonical_edit_name(node.operator), params=dict(node.params), confidence=float(trace.score or 1.0)) for node in trace.nodes]


def infer_pair_script(task_id: str, pair_index: int, input_grid: Grid, output_grid: Grid, *, max_steps: int = 2) -> PairEditScript:
    pair_task = _single_pair_task(task_id, pair_index, input_grid, output_grid)
    delta = encode_pair_delta(pair_task, 0, pair_task.train_pairs[0])
    correspondences = infer_component_correspondences(input_grid, output_grid)
    invariants = summarize_invariants(
        correspondences,
        input_component_count=delta.input_component_count,
        output_component_count=delta.output_component_count,
    )

    all_candidates = list(_make_exact_candidates(pair_task))
    if max_steps >= 2:
        two_step: list[tuple[TraceGraph, float, str]] = []
        for first_trace, first_score, first_source in _first_step_proposals(input_grid):
            intermediate = execute_trace(input_grid, first_trace)
            if intermediate == input_grid:
                continue
            second_task = _single_pair_task(task_id, pair_index, intermediate, output_grid)
            for second_trace, second_score, second_source in _make_exact_candidates(second_task):
                combined = _combine(first_trace, second_trace)
                if execute_trace(input_grid, combined) == output_grid:
                    two_step.append((combined, first_score + second_score, f"{first_source}+{second_source}"))
        all_candidates.extend(two_step)
    candidate = _best_candidate(all_candidates, delta)
    source = "unlabeled"
    if candidate is not None:
        source = "two_step_exact" if len(candidate[0].nodes) > 1 else "single_step_exact"

    if candidate is None:
        edits: list[PrimitiveEdit] = []
        signature = "unknown"
        next_edit = "unknown"
        exact = False
        diagnostics = {"reason": "no_exact_script", "pair_delta": delta.to_dict()}
    else:
        edits = _trace_to_edits(candidate[0])
        signature = script_signature(edits)
        next_edit = next_edit_label(edits)
        exact = True
        diagnostics = {"pair_delta": delta.to_dict(), "candidate_source": candidate[2], "trace_node_count": len(candidate[0].nodes)}
    return PairEditScript(
        task_id=task_id,
        pair_index=pair_index,
        edits=edits,
        source=source,
        exact=exact,
        script_signature=signature,
        next_edit=next_edit,
        correspondences=correspondences,
        invariants=invariants,
        diagnostics=diagnostics,
    )


def pair_script_from_known_steps(task_id: str, pair_index: int, input_grid: Grid, output_grid: Grid, steps: list[dict[str, Any]]) -> PairEditScript:
    base = infer_pair_script(task_id, pair_index, input_grid, output_grid, max_steps=1)
    edits = [PrimitiveEdit(edit=str(step["edit"]), params=dict(step.get("params", {})), confidence=1.0) for step in steps]
    return replace(
        base,
        edits=edits,
        source="synthetic_metadata",
        exact=True,
        script_signature=script_signature(edits),
        next_edit=next_edit_label(edits),
        diagnostics={**base.diagnostics, "script_origin": "metadata"},
    )
