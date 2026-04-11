from __future__ import annotations

import hashlib
import json
from typing import Any

from flex_arc.data.types import ArcTask
from flex_arc.hypothesis.hypothesis_proposer import make_hypothesis_candidate
from flex_arc.hypothesis.types import HypothesisCandidate
from flex_arc.teacher.types import TeacherHypothesis
from flex_arc.traces.types import TraceGraph, TraceNode

# Operators known to the shell
_KNOWN_OPERATORS = frozenset(
    [
        "color_map",
        "recolor_mask",
        "resize_fill",
        "extract_nonzero_bbox",
        "crop_object_bbox",
        "translate_mask",
        "tile_pattern",
        "mask_tile_pattern",
        "reflect",
        "rotate",
        "delete_color",
        "copy",
    ]
)

# Binding rule types known to the shell
_KNOWN_BINDING_RULES = frozenset(
    [
        "static_params",
        "selector:color",
        "selector:component",
        "selector:non_background_bbox",
        "selector:source_bbox",
        "infer_color_map",
    ]
)


def _normalize_operator_name(raw: str) -> str | None:
    """Map raw operator name to a known shell operator, or return None if unknown."""
    raw = raw.strip().lower().replace("-", "_").replace(" ", "_")
    if raw in _KNOWN_OPERATORS:
        return raw
    # Fuzzy fallbacks
    if "color" in raw and "map" in raw:
        return "color_map"
    if "recolor" in raw:
        return "recolor_mask"
    if "crop" in raw or "extract" in raw:
        return "extract_nonzero_bbox"
    if "translate" in raw or "shift" in raw or "move" in raw:
        return "translate_mask"
    if "tile" in raw or "repeat" in raw:
        return "tile_pattern"
    if "reflect" in raw or "flip" in raw:
        return "reflect"
    if "rotat" in raw:
        return "rotate"
    if "delete" in raw or "remove" in raw or "erase" in raw:
        return "delete_color"
    if "fill" in raw or "resize" in raw:
        return "resize_fill"
    if raw in {"identity", "copy"}:
        return "copy"
    return None


def _normalize_binding_rule(raw: str) -> str:
    """Map raw binding rule to known shell binding rule."""
    raw = raw.strip().lower().replace("-", "_").replace(" ", "_")
    if raw in _KNOWN_BINDING_RULES:
        return raw
    if "color" in raw and "selector" in raw:
        return "selector:color"
    if "component" in raw or "object" in raw:
        return "selector:component"
    if "bbox" in raw or "background" in raw:
        return "selector:non_background_bbox"
    return "static_params"


def _build_trace_graph(operator_graph: dict[str, Any]) -> TraceGraph | None:
    """Convert a teacher operator_graph dict to a TraceGraph."""
    nodes_raw = operator_graph.get("nodes", [])
    if not nodes_raw:
        return None
    nodes: list[TraceNode] = []
    for raw_node in nodes_raw:
        op = _normalize_operator_name(str(raw_node.get("operator", "")))
        if op is None:
            return None
        params = dict(raw_node.get("params", {}))
        node_id = str(raw_node.get("node_id", f"n{len(nodes)}"))
        nodes.append(TraceNode(node_id, op, params))
    return TraceGraph(nodes, score=0.5)


def _teacher_hypothesis_id(teacher_hyp: TeacherHypothesis, task: ArcTask) -> str:
    signature = json.dumps({
        "source": teacher_hyp.source,
        "perspective": teacher_hyp.source_perspective,
        "template_type": teacher_hyp.template_type,
        "binding_rule_type": teacher_hyp.binding_rule_type,
        "binding_params": teacher_hyp.binding_params,
        "operator_graph": teacher_hyp.operator_graph,
    }, sort_keys=True)
    digest = hashlib.md5(signature.encode()).hexdigest()[:8]
    return f"{task.task_id}:teacher:{teacher_hyp.source}:{digest}"


def normalize_teacher_hypothesis(
    task: ArcTask,
    teacher_hyp: TeacherHypothesis,
) -> HypothesisCandidate | None:
    """
    Convert a TeacherHypothesis into a HypothesisCandidate usable by the shell.

    Returns None if the teacher output cannot be normalized.
    """
    trace = _build_trace_graph(teacher_hyp.operator_graph)
    if trace is None or not trace.nodes:
        return None

    binding_rule_type = _normalize_binding_rule(teacher_hyp.binding_rule_type)
    template_family = teacher_hyp.template_family or teacher_hyp.template_type
    expected_family = teacher_hyp.template_family or "unknown"

    trace_id = f"teacher_{teacher_hyp.source}_{teacher_hyp.teacher_hypothesis_id}"

    return make_hypothesis_candidate(
        task,
        template_type=teacher_hyp.template_type,
        binding_rule_type=binding_rule_type,
        trace_id=trace_id,
        trace=trace,
        expected_family=expected_family,
        proposal_score=float(teacher_hyp.confidence),
        template_family=template_family,
        binding_params=dict(teacher_hyp.binding_params),
        global_or_local=teacher_hyp.global_or_local,
        expected_output_shape_behavior=teacher_hyp.expected_output_shape_behavior,
        uses_object_correspondence=teacher_hyp.uses_object_correspondence,
        uses_subset_selection=teacher_hyp.uses_subset_selection,
        uses_motif_extraction=teacher_hyp.uses_motif_extraction,
        source_generator=f"teacher_{teacher_hyp.source}",
        source_perspective=teacher_hyp.source_perspective,
        supporting_evidence={"teacher_confidence": teacher_hyp.confidence, "teacher_notes": teacher_hyp.notes},
        metadata={
            "teacher_source": teacher_hyp.source,
            "teacher_hypothesis_id": teacher_hyp.teacher_hypothesis_id,
            "raw_teacher_payload": teacher_hyp.raw_teacher_payload,
        },
    )


def normalize_teacher_hypotheses(
    task: ArcTask,
    teacher_hyps: list[TeacherHypothesis],
) -> list[tuple[TeacherHypothesis, HypothesisCandidate | None]]:
    """
    Normalize a list of teacher hypotheses.

    Returns pairs of (original, normalized_or_None).
    """
    results = []
    for hyp in teacher_hyps:
        normalized = normalize_teacher_hypothesis(task, hyp)
        results.append((hyp, normalized))
    return results


def dedup_candidates(
    candidates: list[tuple[TeacherHypothesis | None, HypothesisCandidate]],
) -> list[tuple[TeacherHypothesis | None, HypothesisCandidate]]:
    """
    Deduplicate by operator+binding signature, keeping the highest confidence.
    """
    seen: dict[str, tuple[float, int, TeacherHypothesis | None, HypothesisCandidate]] = {}
    for teacher_hyp, candidate in candidates:
        signature = repr([
            (node.operator, tuple(sorted(node.params.items())))
            for node in candidate.operator_graph.nodes
        ]) + f"::{candidate.binding_rule_type}::{candidate.source_perspective}"
        existing = seen.get(signature)
        score = candidate.proposal_score
        if existing is None or score > existing[0]:
            seen[signature] = (score, len(seen), teacher_hyp, candidate)
    return [
        (item[2], item[3])
        for item in sorted(seen.values(), key=lambda x: (-x[0], x[1]))
    ]
