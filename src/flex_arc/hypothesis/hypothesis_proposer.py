from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from flex_arc.data.types import ArcTask
from flex_arc.edit_script.script_features import infer_recolor_then_crop_mapping
from flex_arc.edit_script.script_inference import infer_task_script_hints, maybe_apply_script_hints_to_hypotheses
from flex_arc.hypothesis.pair_delta_encoder import summarize_delta_set
from flex_arc.hypothesis.types import HypothesisCandidate, PairDeltaRecord
from flex_arc.operators.execution import execute_trace
from flex_arc.traces.inference import infer_background
from flex_arc.traces.factory import (
    infer_color_map,
    infer_crop_background,
    infer_fill,
    infer_object_recolor_traces,
    infer_tile_pattern_traces,
    infer_translate_traces,
    make_trace_candidates,
)
from flex_arc.traces.types import TraceGraph, TraceNode


@dataclass(frozen=True)
class TaskHypothesisCollection:
    hypotheses: list[HypothesisCandidate]
    shell_hypotheses: list[HypothesisCandidate]
    teacher_collection: Any | None = None


def _operator_signature(trace: TraceGraph) -> str:
    return "->".join(node.operator for node in trace.nodes) or "empty"


def _candidate_signature(hypothesis: HypothesisCandidate) -> str:
    return repr(
        [
            (node.operator, tuple(sorted(node.params.items())))
            for node in hypothesis.operator_graph.nodes
        ]
    ) + f"::{hypothesis.binding_rule_type}::{hypothesis.source_perspective}"


def _infer_post_trace_color_map(task: ArcTask, trace: TraceGraph) -> dict[int, int] | None:
    mapping: dict[int, int] = {}
    changed = False
    for pair in task.train_pairs:
        if pair.output is None:
            return None
        transformed = execute_trace(pair.input, trace)
        if len(transformed) != len(pair.output) or len(transformed[0]) != len(pair.output[0]):
            return None
        for row_t, row_o in zip(transformed, pair.output):
            for src, dst in zip(row_t, row_o):
                existing = mapping.get(src)
                if existing is not None and existing != dst:
                    return None
                mapping[src] = dst
                if src != dst:
                    changed = True
    return mapping if changed else None


def _allow_two_step_script_hint(hints: Any, hypothesis_cfg: dict[str, Any]) -> bool:
    min_second_conf = float(hypothesis_cfg.get("script_min_has_second_edit_confidence", 0.6))
    max_one_step_conf = float(hypothesis_cfg.get("script_max_one_step_sufficient_confidence", 0.7))
    two_step_margin = float(hypothesis_cfg.get("script_two_step_margin", 0.1))
    has_second_support = hints.has_second_edit_confidence if hints.has_second_edit else 1.0 - hints.has_second_edit_confidence
    one_step_support = hints.one_step_sufficient_confidence if hints.one_step_sufficient else 1.0 - hints.one_step_sufficient_confidence
    if not hints.has_second_edit:
        return False
    if has_second_support < min_second_conf:
        return False
    if hints.one_step_sufficient and one_step_support >= max_one_step_conf:
        return False
    return has_second_support >= (one_step_support + two_step_margin)


def _script_conditioned_hypotheses(task: ArcTask, config: dict[str, Any]) -> list[HypothesisCandidate]:
    hypothesis_cfg = config.get("hypothesis", {})
    if not bool(hypothesis_cfg.get("script_prior_enabled", False)):
        return []
    model_path = hypothesis_cfg.get("script_prior_model_path")
    if not model_path:
        return []
    hints = infer_task_script_hints(task, model_path)
    if not _allow_two_step_script_hint(hints, hypothesis_cfg):
        return []
    candidates: list[HypothesisCandidate] = []
    if hints.second_edit == "recolor" and (
        hints.preferred_order == "crop->recolor" or hints.first_edit == "crop"
    ):
        background = infer_background(task.train_pairs[0].input)
        crop_trace = TraceGraph([TraceNode("n0", "extract_nonzero_bbox", {"background": background})], score=0.62)
        mapping = _infer_post_trace_color_map(task, crop_trace)
        if mapping is not None:
            trace = TraceGraph(
                [
                    TraceNode("n0", "extract_nonzero_bbox", {"background": background}),
                    TraceNode("n1", "color_map", {"mapping": mapping}),
                ],
                score=0.72,
            )
            candidates.append(
                make_hypothesis_candidate(
                    task,
                    template_type="two_step_composition",
                    binding_rule_type="static_params",
                    trace_id="script_hint_crop_then_color_map",
                    trace=trace,
                    expected_family="composition_like",
                    proposal_score=0.72,
                    supporting_evidence={
                        "script_hint_first_edit": hints.first_edit,
                        "script_hint_second_edit": hints.second_edit,
                        "script_hint_has_second_edit_confidence": hints.has_second_edit_confidence,
                        "script_hint_one_step_sufficient_confidence": hints.one_step_sufficient_confidence,
                    },
                    source_generator="script_conditioned_proposer",
                    metadata={
                        "operator_signature": "extract_nonzero_bbox->color_map",
                        "script_hint_gate": "two_step_margin_pass",
                    },
                )
            )
    if hints.preferred_order == "recolor->crop" or (hints.first_edit == "recolor" and hints.second_edit == "crop"):
        mapping = infer_recolor_then_crop_mapping(task.train_pairs[0].input, task.train_pairs[0].output)
        if mapping is not None:
            background = infer_background(task.train_pairs[0].input)
            trace = TraceGraph(
                [
                    TraceNode("n0", "color_map", {"mapping": mapping}),
                    TraceNode("n1", "extract_nonzero_bbox", {"background": background}),
                ],
                score=0.72,
            )
            candidates.append(
                make_hypothesis_candidate(
                    task,
                    template_type="two_step_composition",
                    binding_rule_type="static_params",
                    trace_id="script_hint_color_map_then_crop",
                    trace=trace,
                    expected_family="composition_like",
                    proposal_score=0.72,
                    supporting_evidence={
                        "script_hint_first_edit": hints.first_edit,
                        "script_hint_second_edit": hints.second_edit,
                        "script_hint_has_second_edit_confidence": hints.has_second_edit_confidence,
                        "script_hint_one_step_sufficient_confidence": hints.one_step_sufficient_confidence,
                    },
                    source_generator="script_conditioned_proposer",
                    metadata={
                        "operator_signature": "color_map->extract_nonzero_bbox",
                        "script_hint_gate": "two_step_margin_pass",
                    },
                )
            )
    return candidates


def make_hypothesis_candidate(
    task: ArcTask,
    *,
    template_type: str,
    binding_rule_type: str,
    trace_id: str,
    trace: TraceGraph,
    expected_family: str,
    proposal_score: float,
    supporting_evidence: dict[str, Any],
    template_family: str | None = None,
    binding_params: dict[str, Any] | None = None,
    global_or_local: str | None = None,
    expected_output_shape_behavior: str | None = None,
    uses_object_correspondence: bool | None = None,
    uses_subset_selection: bool | None = None,
    uses_motif_extraction: bool | None = None,
    source_generator: str = "symbolic_proposer",
    source_perspective: str = "identity",
    metadata: dict[str, Any] | None = None,
) -> HypothesisCandidate:
    operators = [node.operator for node in trace.nodes]
    has_selector = any("selector" in node.params for node in trace.nodes)
    computed_metadata = metadata or {}
    operator_signature = str(computed_metadata.get("operator_signature") or _operator_signature(trace))
    return HypothesisCandidate(
        hypothesis_id=f"{task.task_id}:{source_perspective}:{template_type}:{trace_id}",
        task_id=task.task_id,
        template_type=template_type,
        binding_rule_type=binding_rule_type,
        operator_graph=trace,
        trace_id=trace_id,
        expected_family=expected_family,
        proposal_score=proposal_score,
        template_family=template_family or expected_family,
        binding_params=binding_params or {},
        composition_depth=max(0, len(trace.nodes) - 1),
        global_or_local=global_or_local or ("local" if has_selector else "global"),
        expected_output_shape_behavior=expected_output_shape_behavior
        or ("changes_shape" if any(op in {"extract_nonzero_bbox", "crop_object_bbox", "resize_fill", "tile_pattern", "mask_tile_pattern"} for op in operators) else "same_shape"),
        uses_object_correspondence=bool(uses_object_correspondence if uses_object_correspondence is not None else any(op in {"translate", "translate_mask"} for op in operators)),
        uses_subset_selection=bool(uses_subset_selection if uses_subset_selection is not None else has_selector),
        uses_motif_extraction=bool(uses_motif_extraction if uses_motif_extraction is not None else any(op in {"tile_pattern", "mask_tile_pattern"} for op in operators)),
        source_generator=source_generator,
        source_perspective=source_perspective,
        supporting_evidence=supporting_evidence,
        metadata={**computed_metadata, "operator_signature": operator_signature},
    )


def _reflect_rotate_hypotheses(task: ArcTask, delta_summary: dict[str, Any]) -> list[HypothesisCandidate]:
    if delta_summary["same_shape_fraction"] < 1.0:
        return []
    out = []
    for axis in ("horizontal", "vertical"):
        out.append(
            make_hypothesis_candidate(
                task,
                template_type="reflect_rotate",
                binding_rule_type="static_params",
                trace_id=f"candidate_reflect_{axis}",
                trace=TraceGraph([TraceNode("n0", "reflect", {"axis": axis})], score=0.2),
                expected_family="reflect_rotate_like",
                proposal_score=0.2,
                supporting_evidence={"same_shape_fraction": delta_summary["same_shape_fraction"]},
                metadata={"operator_signature": "reflect", "axis": axis},
            )
        )
    for k in (1, 2, 3):
        out.append(
            make_hypothesis_candidate(
                task,
                template_type="reflect_rotate",
                binding_rule_type="static_params",
                trace_id=f"candidate_rotate_{k}",
                trace=TraceGraph([TraceNode("n0", "rotate", {"k": k})], score=0.2),
                expected_family="reflect_rotate_like",
                proposal_score=0.2,
                supporting_evidence={"same_shape_fraction": delta_summary["same_shape_fraction"]},
                metadata={"operator_signature": "rotate", "k": k},
            )
        )
    return out


def _delete_hypotheses(task: ArcTask, deltas: list[PairDeltaRecord]) -> list[HypothesisCandidate]:
    removed = set.intersection(*(set(delta.removed_colors) for delta in deltas if delta.removed_colors)) if any(delta.removed_colors for delta in deltas) else set()
    if not removed:
        return []
    background = deltas[0].output_background
    return [
        make_hypothesis_candidate(
            task,
            template_type="object_delete",
            binding_rule_type="static_params",
            trace_id=f"candidate_delete_color_{color}",
            trace=TraceGraph([TraceNode("n0", "delete_color", {"color": color, "fill": background})], score=0.45),
            expected_family="delete_or_isolate_like",
            proposal_score=0.45,
            supporting_evidence={"removed_colors": sorted(removed)},
            metadata={"operator_signature": "delete_color", "color": color, "fill": background},
        )
        for color in sorted(removed)
    ]


def _composition_hypotheses(task: ArcTask, deltas: list[PairDeltaRecord]) -> list[HypothesisCandidate]:
    mapping = infer_color_map(task)
    background = infer_crop_background(task)
    if mapping is None or background is None:
        return []
    out: list[HypothesisCandidate] = []
    for trace_id, nodes in (
        (
            "compose_crop_then_color_map",
            [TraceNode("n0", "extract_nonzero_bbox", {"background": background}), TraceNode("n1", "color_map", {"mapping": mapping})],
        ),
        (
            "compose_color_map_then_crop",
            [TraceNode("n0", "color_map", {"mapping": mapping}), TraceNode("n1", "extract_nonzero_bbox", {"background": background})],
        ),
    ):
        out.append(
            make_hypothesis_candidate(
                task,
                template_type="two_step_composition",
                binding_rule_type="static_params",
                trace_id=trace_id,
                trace=TraceGraph(nodes, score=0.3),
                expected_family="composition_like",
                proposal_score=0.3,
                supporting_evidence={"palette_change": True, "crop_background": background},
                metadata={"operator_signature": "->".join(node.operator for node in nodes)},
            )
        )
    return out


def propose_base_task_hypotheses(
    task: ArcTask,
    deltas: list[PairDeltaRecord],
    config: dict[str, Any],
) -> list[HypothesisCandidate]:
    summary = summarize_delta_set(deltas)
    hypotheses: list[HypothesisCandidate] = []

    mapping = infer_color_map(task)
    if mapping is not None:
        hypotheses.append(
            make_hypothesis_candidate(
                task,
                template_type="global_color_permutation",
                binding_rule_type="static_params",
                trace_id="color_map",
                trace=TraceGraph([TraceNode("n0", "color_map", {"mapping": mapping})], score=0.8),
                expected_family="recolor_like",
                proposal_score=0.8,
                supporting_evidence={"palette_change_fraction": summary["palette_change_fraction"], "mapping_size": len(mapping)},
                metadata={"operator_signature": "color_map", "mapping": mapping},
            )
        )

    fill = infer_fill(task)
    if fill is not None:
        shape, color = fill
        hypotheses.append(
            make_hypothesis_candidate(
                task,
                template_type="constant_fill",
                binding_rule_type="static_params",
                trace_id=f"candidate_resize_fill_{shape[0]}x{shape[1]}_{color}",
                trace=TraceGraph([TraceNode("n0", "resize_fill", {"height": shape[0], "width": shape[1], "value": color})], score=0.65),
                expected_family="constant_fill_like",
                proposal_score=0.65,
                supporting_evidence={"shape": list(shape), "color": color},
                metadata={"operator_signature": "resize_fill", "color": color},
            )
        )

    for candidate in infer_object_recolor_traces(task):
        selector = (candidate.metadata or {}).get("selector", {})
        hypotheses.append(
            make_hypothesis_candidate(
                task,
                template_type="subset_recolor",
                binding_rule_type=f"selector:{selector.get('type', 'unknown')}",
                trace_id=candidate.trace_id,
                trace=candidate.trace,
                expected_family="recolor_like",
                proposal_score=max(0.6, candidate.prior_score),
                supporting_evidence={"changed_fraction_mean": sum(delta.changed_fraction for delta in deltas) / max(1, len(deltas))},
                metadata={**(candidate.metadata or {}), "operator_signature": "recolor_mask"},
            )
        )

    for candidate in make_trace_candidates(task, "crop_nonzero_bbox"):
        if "fallback" in candidate.trace_id:
            continue
        hypotheses.append(
            make_hypothesis_candidate(
                task,
                template_type="crop_salient_region",
                binding_rule_type="selector:non_background_bbox" if "nonzero" in candidate.trace_id else "selector:component",
                trace_id=candidate.trace_id,
                trace=candidate.trace,
                expected_family="crop_like",
                proposal_score=max(0.55, candidate.prior_score),
                supporting_evidence={"bbox_crop_fraction": summary["bbox_crop_fraction"]},
                metadata={**(candidate.metadata or {}), "operator_signature": "->".join(node.operator for node in candidate.trace.nodes)},
            )
        )

    for candidate in infer_translate_traces(task):
        hypotheses.append(
            make_hypothesis_candidate(
                task,
                template_type="rigid_translation",
                binding_rule_type="selector:component",
                trace_id=candidate.trace_id,
                trace=candidate.trace,
                expected_family="translate_like",
                proposal_score=max(0.6, candidate.prior_score),
                supporting_evidence={"translation_fraction": summary["translation_fraction"]},
                metadata={**(candidate.metadata or {}), "operator_signature": "translate_mask"},
            )
        )

    for candidate in infer_tile_pattern_traces(task):
        hypotheses.append(
            make_hypothesis_candidate(
                task,
                template_type="motif_tile_fill",
                binding_rule_type="selector:source_bbox",
                trace_id=candidate.trace_id,
                trace=candidate.trace,
                expected_family="tile_like",
                proposal_score=max(0.6, candidate.prior_score),
                supporting_evidence={"tile_fraction": summary["tile_fraction"]},
                metadata={**(candidate.metadata or {}), "operator_signature": "->".join(node.operator for node in candidate.trace.nodes)},
            )
        )

    hypotheses.extend(_reflect_rotate_hypotheses(task, summary))
    hypotheses.extend(_delete_hypotheses(task, deltas))
    hypotheses.extend(_composition_hypotheses(task, deltas))

    dedup: dict[str, HypothesisCandidate] = {}
    for hypothesis in hypotheses:
        signature = _candidate_signature(hypothesis)
        dedup.setdefault(signature, hypothesis)
    return sorted(dedup.values(), key=lambda item: item.proposal_score, reverse=True)


def propose_non_teacher_task_hypotheses(
    task: ArcTask,
    deltas: list[PairDeltaRecord],
    config: dict[str, Any],
) -> list[HypothesisCandidate]:
    generator_cfg = config.get("hypothesis", {}).get("generator", {})
    if not bool(generator_cfg.get("enabled", False)):
        hypotheses = _merge_candidate_sets(
            propose_base_task_hypotheses(task, deltas, config),
            _script_conditioned_hypotheses(task, config),
        )
        return maybe_apply_script_hints_to_hypotheses(task, deltas, hypotheses, config)
    from flex_arc.hypothesis.plan6_generator import generate_plan6_hypotheses

    hypotheses = _merge_candidate_sets(
        generate_plan6_hypotheses(task, deltas, config),
        _script_conditioned_hypotheses(task, config),
    )
    return maybe_apply_script_hints_to_hypotheses(task, deltas, hypotheses, config)


def _merge_candidate_sets(*candidate_sets: list[HypothesisCandidate]) -> list[HypothesisCandidate]:
    dedup: dict[str, HypothesisCandidate] = {}
    for candidates in candidate_sets:
        for hypothesis in candidates:
            signature = _candidate_signature(hypothesis)
            existing = dedup.get(signature)
            if existing is None or hypothesis.proposal_score > existing.proposal_score:
                dedup[signature] = hypothesis
    return sorted(dedup.values(), key=lambda item: item.proposal_score, reverse=True)


def propose_task_hypotheses(
    task: ArcTask,
    deltas: list[PairDeltaRecord],
    config: dict[str, Any],
) -> list[HypothesisCandidate]:
    return collect_task_hypotheses(task, deltas, config).hypotheses


def collect_task_hypotheses(
    task: ArcTask,
    deltas: list[PairDeltaRecord],
    config: dict[str, Any],
) -> TaskHypothesisCollection:
    hypothesis_cfg = config.get("hypothesis", {})
    shell_hypotheses = propose_non_teacher_task_hypotheses(task, deltas, config)
    if not bool(hypothesis_cfg.get("teacher_enabled", False)):
        return TaskHypothesisCollection(hypotheses=shell_hypotheses, shell_hypotheses=shell_hypotheses, teacher_collection=None)

    from flex_arc.teacher.teacher_runtime import collect_teacher_candidate_pairs

    teacher_collection = collect_teacher_candidate_pairs(
        task,
        deltas,
        config,
        shell_candidates=shell_hypotheses,
        respect_teacher_enabled=True,
    )
    teacher_hypotheses = [candidate for _, candidate in teacher_collection.pairs]
    if not teacher_hypotheses:
        return TaskHypothesisCollection(hypotheses=shell_hypotheses, shell_hypotheses=shell_hypotheses, teacher_collection=teacher_collection)
    if not bool(hypothesis_cfg.get("teacher_merge_base_proposals", True)):
        return TaskHypothesisCollection(hypotheses=teacher_hypotheses, shell_hypotheses=shell_hypotheses, teacher_collection=teacher_collection)
    return TaskHypothesisCollection(
        hypotheses=_merge_candidate_sets(teacher_hypotheses, shell_hypotheses),
        shell_hypotheses=shell_hypotheses,
        teacher_collection=teacher_collection,
    )
