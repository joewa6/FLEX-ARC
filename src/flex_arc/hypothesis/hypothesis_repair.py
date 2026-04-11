"""
Targeted hypothesis repair.

Rule: given a specific failure mode, mutate only the minimal failing part of the
current hypothesis.  Re-proposing from the shell is the wrong move — it wastes
budget on candidates that have already been evaluated.

Implemented strategies
----------------------
wrong_parameter  (constant_fill / resize_fill)
    Keep shape fixed.  Enumerate all 10 ARC colours as fill value.
    Cost: up to 9 extra falsification calls per near-exact task.

color_mismatch   (reflect_rotate — reflect / rotate operators)
    Keep geometry fixed.  Infer a post-transform colour mapping from training
    pairs (apply geometry → compare with actual output → extract colour remap).
    Require the mapping to be perfectly consistent across ALL training pairs.
    If consistent, compose geometry → color_map and re-falsify.
    Cost: 1–5 extra falsification calls per near-exact task.

Fallback
    For other failure modes, fall back to the old shell re-proposal approach
    (changed-template swap), which is cheap and occasionally useful.
"""
from __future__ import annotations

import dataclasses
from collections import Counter
from typing import Any

from flex_arc.data.types import ArcTask, Grid
from flex_arc.edit_script.script_inference import infer_task_script_hints, score_hypothesis_with_script_hints
from flex_arc.operators.execution import execute_trace
from flex_arc.traces.types import TraceGraph, TraceNode
from flex_arc.hypothesis.hypothesis_proposer import make_hypothesis_candidate, propose_task_hypotheses
from flex_arc.hypothesis.types import HypothesisCandidate, HypothesisEvaluation, PairDeltaRecord, RepairRecord

# All valid ARC pixel values.
_ARC_COLORS = list(range(10))


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #

def _infer_color_remap(
    task: ArcTask,
    geo_trace: TraceGraph,
) -> dict[int, int] | None:
    """
    Apply a geometric trace to every training input, then build a colour
    mapping from the resulting grid to the actual output.

    Returns None if:
    - Any pair fails to produce the right output shape after geometry.
    - The mapping is inconsistent across pairs (different target for same source colour).
    - The mapping is trivial (identity — no colours changed).
    """
    combined: dict[int, int] = {}
    for pair in task.train_pairs:
        if pair.output is None:
            return None
        try:
            transformed: Grid = execute_trace(pair.input, geo_trace)
        except Exception:
            return None

        if len(transformed) != len(pair.output) or len(transformed[0]) != len(pair.output[0]):
            return None

        for row_t, row_o in zip(transformed, pair.output):
            for ct, co in zip(row_t, row_o):
                if ct != co:
                    if ct in combined and combined[ct] != co:
                        return None  # inconsistent across pairs
                    combined[ct] = co

    # Reject trivial (identity) mappings
    if not combined:
        return None
    return combined


def _clone_with_new_node_param(
    task: ArcTask,
    base: HypothesisCandidate,
    node_index: int,
    param_key: str,
    param_value: Any,
    new_trace_id_suffix: str,
    repair_tag: str,
) -> HypothesisCandidate:
    """Return a new hypothesis identical to *base* except one param on one node."""
    old_node = base.operator_graph.nodes[node_index]
    new_params = {**old_node.params, param_key: param_value}
    new_node = dataclasses.replace(old_node, params=new_params)
    new_nodes = list(base.operator_graph.nodes)
    new_nodes[node_index] = new_node
    new_trace = dataclasses.replace(base.operator_graph, nodes=new_nodes)
    new_trace_id = f"{base.trace_id}_{new_trace_id_suffix}"
    return make_hypothesis_candidate(
        task,
        template_type=base.template_type,
        binding_rule_type=base.binding_rule_type,
        trace_id=new_trace_id,
        trace=new_trace,
        expected_family=base.expected_family,
        proposal_score=base.proposal_score,
        supporting_evidence={**base.supporting_evidence, "repair": repair_tag},
        template_family=base.template_family or base.expected_family,
        source_generator="repair_parameter_sweep",
        source_perspective=base.source_perspective,
        metadata={**(base.metadata or {}), "repair_strategy": repair_tag},
    )


# --------------------------------------------------------------------------- #
# Strategy 1: wrong_parameter → parameter sweep
# --------------------------------------------------------------------------- #

def _repairs_wrong_parameter(
    task: ArcTask,
    evaluation: HypothesisEvaluation,
    budget: int,
) -> list[tuple[HypothesisCandidate, RepairRecord]]:
    """
    For constant_fill / resize_fill with wrong_parameter:
    keep height/width fixed, enumerate all other fill colours.
    """
    hyp = evaluation.hypothesis
    repairs: list[tuple[HypothesisCandidate, RepairRecord]] = []

    for node_idx, node in enumerate(hyp.operator_graph.nodes):
        if node.operator != "resize_fill":
            continue
        current_color: int = int(node.params.get("value", -1))
        for color in _ARC_COLORS:
            if color == current_color:
                continue
            repaired = _clone_with_new_node_param(
                task, hyp, node_idx, "value", color,
                f"color{color}", f"resize_fill_color{color}",
            )
            repairs.append((
                repaired,
                RepairRecord(
                    repair_type="change_parameterization",
                    description=f"resize_fill: try fill color {color} (was {current_color})",
                    metadata={
                        "strategy": "parameter_sweep",
                        "param": "value",
                        "from": current_color,
                        "to": color,
                    },
                ),
            ))
            if len(repairs) >= budget:
                return repairs

    return repairs


# --------------------------------------------------------------------------- #
# Strategy 2: color_mismatch → geometry + inferred colour remap
# --------------------------------------------------------------------------- #

def _repairs_color_mismatch(
    task: ArcTask,
    evaluation: HypothesisEvaluation,
    budget: int,
    config: dict[str, Any],
) -> list[tuple[HypothesisCandidate, RepairRecord]]:
    """
    For single-step geometric/local transforms with color mismatch or missing
    second-step recolor:
    keep the geometric operator, infer a post-transform colour mapping from
    training pairs, and compose geometry→color_map if the mapping is consistent.
    """
    hyp = evaluation.hypothesis
    if len(hyp.operator_graph.nodes) != 1:
        return []
    if hyp.operator_graph.nodes[0].operator in {"color_map", "recolor", "recolor_mask", "resize_fill"}:
        return []
    hypothesis_cfg = config.get("hypothesis", {})
    model_path = hypothesis_cfg.get("script_prior_model_path")
    if bool(hypothesis_cfg.get("script_prior_enabled", False)) and model_path:
        hints = infer_task_script_hints(task, model_path)
        if hints.has_second_edit and hints.second_edit not in {"recolor", "none"}:
            return []

    geo_node = hyp.operator_graph.nodes[0]
    geo_trace = TraceGraph([geo_node])
    color_map = _infer_color_remap(task, geo_trace)
    if color_map is None:
        return []

    # Build composed trace: geometry → color_map
    map_node = TraceNode("n1", "color_map", {"mapping": color_map})
    composed_trace = TraceGraph(
        nodes=[geo_node, map_node],
        score=hyp.operator_graph.score,
    )
    new_trace_id = f"{hyp.trace_id}_colorremap_{'_'.join(f'{k}to{v}' for k, v in sorted(color_map.items()))}"
    repaired = make_hypothesis_candidate(
        task,
        template_type="reflect_rotate",
        binding_rule_type=hyp.binding_rule_type,
        trace_id=new_trace_id,
        trace=composed_trace,
        expected_family=hyp.expected_family,
        proposal_score=hyp.proposal_score,
        supporting_evidence={**hyp.supporting_evidence, "repair": "color_remap"},
        template_family=hyp.template_family or hyp.expected_family,
        source_generator="repair_color_remap",
        source_perspective=hyp.source_perspective,
        metadata={
            **(hyp.metadata or {}),
            "repair_strategy": "color_remap",
            "color_map": color_map,
            "operator_signature": f"{geo_node.operator}->color_map",
        },
    )
    return [(
        repaired,
        RepairRecord(
            repair_type="add_color_remap",
            description=f"{geo_node.operator} + inferred color_map {color_map}",
            metadata={
                "strategy": "color_remap",
                "geo_op": geo_node.operator,
                "color_map": color_map,
            },
        ),
    )]


# --------------------------------------------------------------------------- #
# Strategy 3: fallback — shell re-proposal (old behaviour, kept for other modes)
# --------------------------------------------------------------------------- #

def _repairs_fallback(
    task: ArcTask,
    evaluation: HypothesisEvaluation,
    deltas: list[PairDeltaRecord],
    config: dict[str, Any],
    budget: int,
) -> list[tuple[HypothesisCandidate, RepairRecord]]:
    """
    For failure modes without a targeted strategy, re-propose from the shell
    and return candidates with a different template or operator.
    """
    dominant = evaluation.failure_summary.get("dominant_failure")
    candidates = propose_task_hypotheses(task, deltas, config)
    hypothesis_cfg = config.get("hypothesis", {})
    model_path = hypothesis_cfg.get("script_prior_model_path")
    if bool(hypothesis_cfg.get("script_prior_enabled", False)) and model_path:
        hints = infer_task_script_hints(task, model_path)
        candidates = sorted(
            candidates,
            key=lambda candidate: score_hypothesis_with_script_hints(
                candidate,
                hints,
                weight=float(hypothesis_cfg.get("script_prior_weight", 0.35)),
            )[0],
            reverse=True,
        )
    repairs: list[tuple[HypothesisCandidate, RepairRecord]] = []
    for candidate in candidates:
        if candidate.trace_id == evaluation.hypothesis.trace_id:
            continue
        if (
            candidate.template_type != evaluation.hypothesis.template_type
            and dominant not in {"wrong_transform_class", "composition_order_failure"}
        ):
            continue
        if (
            candidate.binding_rule_type == evaluation.hypothesis.binding_rule_type
            and candidate.template_type == evaluation.hypothesis.template_type
            and dominant == "binding_failure"
        ):
            continue
        repair_type = "swap_operator"
        if dominant == "binding_failure":
            repair_type = "adjust_binding_rule"
        elif dominant == "composition_order_failure":
            repair_type = "reorder_steps"
        repairs.append((
            candidate,
            RepairRecord(
                repair_type=repair_type,
                description=f"{repair_type}: {evaluation.hypothesis.trace_id} → {candidate.trace_id}",
                metadata={
                    "from_trace": evaluation.hypothesis.trace_id,
                    "to_trace": candidate.trace_id,
                    "dominant_failure": dominant,
                },
            ),
        ))
        if len(repairs) >= budget:
            break
    return repairs


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def propose_repairs(
    task: ArcTask,
    evaluation: HypothesisEvaluation,
    deltas: list[PairDeltaRecord],
    config: dict[str, Any],
    *,
    budget: int = 3,
) -> list[tuple[HypothesisCandidate, RepairRecord]]:
    """
    Propose targeted repairs for a near-consistent hypothesis.

    Dispatch order (most targeted first):
    1. wrong_parameter   → parameter sweep (constant_fill colour enumeration)
    2. color_mismatch    → geometry + inferred colour remap (reflect_rotate)
    3. fallback          → shell re-proposal (other failure modes)
    """
    if evaluation.exact_consistency >= 1.0:
        return []

    dominant = str(evaluation.failure_summary.get("dominant_failure") or "")

    # Strategy 1: parameter sweep
    if dominant == "wrong_parameter":
        repairs = _repairs_wrong_parameter(task, evaluation, budget)
        if repairs:
            return repairs

    # Strategy 2: colour remap under fixed geometry
    if dominant in {"color_mismatch", "composition_order_failure", "wrong_transform_class"}:
        repairs = _repairs_color_mismatch(task, evaluation, budget, config)
        if repairs:
            return repairs

    # Strategy 3: fallback
    return _repairs_fallback(task, evaluation, deltas, config, budget)
