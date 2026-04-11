from __future__ import annotations

import copy
from collections import Counter
from typing import Any

from flex_arc.augment.task_perspectives import TaskPerspective, generate_task_perspectives
from flex_arc.data.types import ArcTask
from flex_arc.hypothesis.hypothesis_proposer import make_hypothesis_candidate, propose_base_task_hypotheses
from flex_arc.hypothesis.types import HypothesisCandidate, PairDeltaRecord
from flex_arc.traces.inference import bbox_for_cells, component_cells, infer_background
from flex_arc.traces.types import TraceGraph, TraceNode


def _copy_config_without_generator(config: dict[str, Any]) -> dict[str, Any]:
    local = copy.deepcopy(config)
    local.setdefault("hypothesis", {}).setdefault("generator", {})["enabled"] = False
    return local


def _trace_signature(hypothesis: HypothesisCandidate) -> str:
    return repr([(node.operator, node.params) for node in hypothesis.operator_graph.nodes])


def _lift_hypothesis_from_perspective(
    task: ArcTask,
    hypothesis: HypothesisCandidate,
    perspective: TaskPerspective,
) -> HypothesisCandidate:
    if perspective.name == "identity":
        return hypothesis
    lifted_nodes = [
        TraceNode("p0", perspective.transform.name, dict(perspective.transform.params)),
        *[
            TraceNode(f"p{idx + 1}_{node.node_id}", node.operator, dict(node.params))
            for idx, node in enumerate(hypothesis.operator_graph.nodes)
        ],
        TraceNode(f"p{len(hypothesis.operator_graph.nodes) + 1}", perspective.inverse.name, dict(perspective.inverse.params)),
    ]
    lifted_trace = TraceGraph(lifted_nodes, score=max(0.0, hypothesis.operator_graph.score - 0.03))
    return make_hypothesis_candidate(
        task,
        template_type=hypothesis.template_type,
        binding_rule_type=hypothesis.binding_rule_type,
        trace_id=f"{hypothesis.trace_id}__{perspective.name}",
        trace=lifted_trace,
        expected_family=hypothesis.expected_family,
        proposal_score=max(0.05, hypothesis.proposal_score - 0.03),
        template_family=hypothesis.template_family or hypothesis.expected_family,
        binding_params=dict(hypothesis.binding_params),
        global_or_local=hypothesis.global_or_local,
        expected_output_shape_behavior=hypothesis.expected_output_shape_behavior,
        uses_object_correspondence=hypothesis.uses_object_correspondence,
        uses_subset_selection=hypothesis.uses_subset_selection,
        uses_motif_extraction=hypothesis.uses_motif_extraction,
        source_generator=f"perspective_{hypothesis.source_generator}",
        source_perspective=perspective.name,
        supporting_evidence={
            **hypothesis.supporting_evidence,
            "perspective_name": perspective.name,
            "perspective_transform": perspective.transform.name,
        },
        metadata={
            **hypothesis.metadata,
            "lifted_from_trace_id": hypothesis.trace_id,
            "source_task_id": perspective.metadata.get("source_task_id", task.task_id),
            "source_perspective": perspective.name,
            "perspective_transform": {
                "name": perspective.transform.name,
                "params": perspective.transform.params,
            },
            "inverse_perspective_transform": {
                "name": perspective.inverse.name,
                "params": perspective.inverse.params,
            },
        },
    )


def _make_selector_from_first_pair(task: ArcTask) -> tuple[dict[str, Any], int | None, int]:
    pair = task.train_pairs[0]
    background = infer_background(pair.input)
    components = component_cells(pair.input, background=background)
    if not components:
        return {"type": "color", "color": background}, background, background
    component = max(components, key=len)
    color = pair.input[component[0][0]][component[0][1]]
    bbox = bbox_for_cells(component)
    selector = {
        "type": "component",
        "color": color,
        "area": len(component),
        "bbox_shape": [bbox[2] - bbox[0], bbox[3] - bbox[1]],
        "background": background,
    }
    return selector, int(color), background


def _enumerate_translation_hypotheses(task: ArcTask, deltas: list[PairDeltaRecord]) -> list[HypothesisCandidate]:
    hints = [delta.translation_hint for delta in deltas if delta.translation_hint is not None]
    if len(hints) != len(deltas):
        return []
    offsets = {(int(hint["dr"]), int(hint["dc"])) for hint in hints}
    if len(offsets) != 1:
        return []
    dr, dc = next(iter(offsets))
    if dr == 0 and dc == 0:
        return []
    selector, color, background = _make_selector_from_first_pair(task)
    traces = [
        (
            "plan6_translate_component",
            TraceGraph([TraceNode("n0", "translate_mask", {"selector": selector, "dr": dr, "dc": dc, "fill": background})], score=0.58),
            "selector:component",
        ),
        (
            "plan6_translate_color",
            TraceGraph([TraceNode("n0", "translate_mask", {"selector": {"type": "color", "color": color}, "dr": dr, "dc": dc, "fill": background})], score=0.52),
            "selector:color",
        ),
    ]
    return [
        make_hypothesis_candidate(
            task,
            template_type="rigid_translation",
            binding_rule_type=binding_rule_type,
            trace_id=trace_id,
            trace=trace,
            expected_family="translate_like",
            proposal_score=float(trace.score),
            source_generator="weak_family_enumerator",
            supporting_evidence={"translation_hint": {"dr": dr, "dc": dc}},
            metadata={"operator_signature": "translate_mask", "enumeration_kind": "translation_hint"},
        )
        for trace_id, trace, binding_rule_type in traces
    ]


def _enumerate_tile_hypotheses(task: ArcTask, deltas: list[PairDeltaRecord]) -> list[HypothesisCandidate]:
    hints = [delta.tile_hint for delta in deltas if delta.tile_hint is not None]
    if len(hints) != len(deltas):
        return []
    layouts = {(int(hint["rows"]), int(hint["cols"]), str(hint.get("source", "whole"))) for hint in hints}
    if len(layouts) != 1:
        return []
    rows, cols, source = next(iter(layouts))
    if rows <= 1 and cols <= 1:
        return []
    source_bbox = deltas[0].input_non_background_bbox if source == "non_background_bbox" else None
    trace = TraceGraph([TraceNode("n0", "tile_pattern", {"source_bbox": source_bbox, "rows": rows, "cols": cols})], score=0.57)
    return [
        make_hypothesis_candidate(
            task,
            template_type="motif_tile_fill",
            binding_rule_type="selector:source_bbox" if source_bbox is not None else "static_params",
            trace_id=f"plan6_tile_{source}_{rows}x{cols}",
            trace=trace,
            expected_family="tile_like",
            proposal_score=0.57,
            source_generator="weak_family_enumerator",
            supporting_evidence={"tile_hint": {"rows": rows, "cols": cols, "source": source}},
            metadata={"operator_signature": "tile_pattern", "enumeration_kind": "tile_hint", "source_bbox": source_bbox},
        )
    ]


def _enumerate_crop_hypotheses(task: ArcTask, deltas: list[PairDeltaRecord]) -> list[HypothesisCandidate]:
    matching = [
        delta for delta in deltas
        if delta.crop_hint is not None and bool(delta.crop_hint.get("bbox_shape_matches_output"))
    ]
    if len(matching) != len(deltas):
        return []
    background_counts = Counter(int(delta.input_background) for delta in deltas)
    background = background_counts.most_common(1)[0][0]
    hypotheses = [
        make_hypothesis_candidate(
            task,
            template_type="crop_salient_region",
            binding_rule_type="selector:non_background_bbox",
            trace_id=f"plan6_crop_nonzero_bg_{background}",
            trace=TraceGraph([TraceNode("n0", "extract_nonzero_bbox", {"background": background})], score=0.6),
            expected_family="crop_like",
            proposal_score=0.6,
            source_generator="weak_family_enumerator",
            supporting_evidence={"background": background, "crop_match_fraction": 1.0},
            metadata={"operator_signature": "extract_nonzero_bbox", "enumeration_kind": "crop_hint"},
        )
    ]
    selector, color, _ = _make_selector_from_first_pair(task)
    hypotheses.append(
        make_hypothesis_candidate(
            task,
            template_type="crop_salient_region",
            binding_rule_type="selector:component",
            trace_id=f"plan6_crop_component_{color}",
            trace=TraceGraph([TraceNode("n0", "crop_object_bbox", {"selector": selector, "margin": 0, "background": background})], score=0.52),
            expected_family="crop_like",
            proposal_score=0.52,
            source_generator="weak_family_enumerator",
            supporting_evidence={"background": background, "selector_color": color},
            metadata={"operator_signature": "crop_object_bbox", "enumeration_kind": "crop_hint"},
        )
    )
    return hypotheses


def _enumerate_delete_hypotheses(task: ArcTask, deltas: list[PairDeltaRecord]) -> list[HypothesisCandidate]:
    colors = sorted({int(color) for delta in deltas for color in delta.removed_colors})
    if not colors:
        return []
    background = Counter(int(delta.output_background) for delta in deltas).most_common(1)[0][0]
    return [
        make_hypothesis_candidate(
            task,
            template_type="object_delete",
            binding_rule_type="static_params",
            trace_id=f"plan6_delete_color_{color}",
            trace=TraceGraph([TraceNode("n0", "delete_color", {"color": color, "fill": background})], score=0.4),
            expected_family="delete_or_isolate_like",
            proposal_score=0.4,
            source_generator="weak_family_enumerator",
            supporting_evidence={"removed_color": color, "fill": background},
            metadata={"operator_signature": "delete_color", "enumeration_kind": "removed_color_union"},
        )
        for color in colors
    ]


def _enumerate_constant_fill_hypotheses(task: ArcTask) -> list[HypothesisCandidate]:
    outputs = [pair.output for pair in task.train_pairs if pair.output is not None]
    if not outputs:
        return []
    shape_counts = Counter((len(grid), len(grid[0])) for grid in outputs)
    value_counts = Counter(value for grid in outputs for row in grid for value in row)
    shape, _ = shape_counts.most_common(1)[0]
    value, _ = value_counts.most_common(1)[0]
    return [
        make_hypothesis_candidate(
            task,
            template_type="constant_fill",
            binding_rule_type="static_params",
            trace_id=f"plan6_resize_fill_{shape[0]}x{shape[1]}_{value}",
            trace=TraceGraph([TraceNode("n0", "resize_fill", {"height": shape[0], "width": shape[1], "value": value})], score=0.38),
            expected_family="constant_fill_like",
            proposal_score=0.38,
            source_generator="weak_family_enumerator",
            supporting_evidence={"shape": list(shape), "color": int(value)},
            metadata={"operator_signature": "resize_fill", "enumeration_kind": "mode_output_shape_color"},
        )
    ]


def _enumerate_weak_family_hypotheses(
    task: ArcTask,
    deltas: list[PairDeltaRecord],
    config: dict[str, Any],
) -> list[HypothesisCandidate]:
    generator_cfg = config.get("hypothesis", {}).get("generator", {})
    if not bool(generator_cfg.get("weak_family_enumerator", True)):
        return []
    hypotheses: list[HypothesisCandidate] = []
    hypotheses.extend(_enumerate_translation_hypotheses(task, deltas))
    hypotheses.extend(_enumerate_tile_hypotheses(task, deltas))
    hypotheses.extend(_enumerate_crop_hypotheses(task, deltas))
    hypotheses.extend(_enumerate_delete_hypotheses(task, deltas))
    hypotheses.extend(_enumerate_constant_fill_hypotheses(task))
    return hypotheses


def generate_plan6_hypotheses(
    task: ArcTask,
    deltas: list[PairDeltaRecord],
    config: dict[str, Any],
) -> list[HypothesisCandidate]:
    local_config = _copy_config_without_generator(config)
    hypotheses = propose_base_task_hypotheses(task, deltas, local_config)
    generator_cfg = config.get("hypothesis", {}).get("generator", {})
    perspectives = generate_task_perspectives(task, generator_cfg.get("perspectives", {}))
    for perspective in perspectives:
        if perspective.name == "identity":
            continue
        perspective_deltas = deltas if perspective.name == "identity" else []
        if not perspective_deltas:
            from flex_arc.hypothesis.pair_delta_encoder import encode_task_deltas

            perspective_deltas = encode_task_deltas(
                perspective.task,
                max_candidate_parses=int(config.get("model", {}).get("max_candidate_parses", 4)),
            )
        perspective_candidates = propose_base_task_hypotheses(perspective.task, perspective_deltas, local_config)
        hypotheses.extend(_lift_hypothesis_from_perspective(task, candidate, perspective) for candidate in perspective_candidates)
    hypotheses.extend(_enumerate_weak_family_hypotheses(task, deltas, config))
    dedup: dict[str, HypothesisCandidate] = {}
    for hypothesis in hypotheses:
        signature = _trace_signature(hypothesis)
        incumbent = dedup.get(signature)
        if incumbent is None:
            dedup[signature] = hypothesis
            continue
        if hypothesis.source_generator == "weak_family_enumerator" and incumbent.source_generator == "symbolic_proposer":
            dedup[signature] = hypothesis
            continue
        if (
            hypothesis.proposal_score,
            int(hypothesis.source_perspective == "identity"),
            int(hypothesis.source_generator == "symbolic_proposer"),
        ) > (
            incumbent.proposal_score,
            int(incumbent.source_perspective == "identity"),
            int(incumbent.source_generator == "symbolic_proposer"),
        ):
            dedup[signature] = hypothesis
    return sorted(
        dedup.values(),
        key=lambda item: (
            item.proposal_score,
            int(item.source_perspective == "identity"),
            int(item.source_generator == "symbolic_proposer"),
        ),
        reverse=True,
    )
