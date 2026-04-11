from __future__ import annotations

from collections import Counter
from statistics import mean, pstdev
from typing import Any

from flex_arc.analysis.proposal_recall import classify_task_family
from flex_arc.data.types import ArcTask
from flex_arc.hypothesis.pair_delta_encoder import summarize_delta_set
from flex_arc.hypothesis.types import BindingInference, HypothesisCandidate, HypothesisEvaluation, PairDeltaRecord

OUTCOME_LABELS = [
    "exact_consistent",
    # --- near subtypes (finer-grained than the old single "near_consistent") ---
    "near_color",           # dominant_failure == color_mismatch  (554 rows)
    "near_local",           # dominant_failure in {partial_local_match, wrong_parameter}  (548 rows)
    "near_composition",     # dominant_failure == composition_order_failure  (21 rows)
    "near_shape",           # output_shape_mismatch present  (26 rows)
    "near_repairable",      # repair_label == repair_helped, not already above  (468 rows)
    "near_generic",         # near but no clear sub-pattern
    # --- hard failure modes ---
    "inconsistent_parse",
    "inconsistent_binding",
    "inconsistent_transform",
    "inconsistent_composition",
    "inconsistent_output_shape",
    "junk_hypothesis",
]

# Keep a "near_consistent" alias list for backward compatibility in survival check
NEAR_OUTCOME_LABELS = {
    "near_color",
    "near_local",
    "near_composition",
    "near_shape",
    "near_repairable",
    "near_generic",
}

FAILURE_MODE_LABELS = [
    "exact",
    # near subtypes mirror outcome labels
    "near_color",
    "near_local",
    "near_composition",
    "near_shape",
    "near_repairable",
    "near_generic",
    # hard failures
    "parse",
    "binding",
    "transform",
    "composition",
    "output_shape",
    "junk",
]

REPAIR_LABELS = [
    "repair_not_attempted",
    "repair_failed",
    "repair_helped",
]

NUMERIC_FEATURE_KEYS = [
    "pair_count",
    "same_shape_fraction",
    "palette_change_fraction",
    "translation_fraction",
    "tile_fraction",
    "bbox_crop_fraction",
    "mean_changed_fraction",
    "mean_input_component_count",
    "mean_output_component_count",
    "shape_delta_abs_sum",
    "operator_len",
    "composition_depth",
    "free_param_count",
    "proposal_score",
    "binding_success_fraction",
    "binding_param_count_mean",
    "binding_param_count_std",
    "binding_selected_cell_count_mean",
    "binding_selected_cell_count_std",
    "binding_unique_rule_shapes",
    "uses_binding",
    "uses_subset_selector",
    "changes_output_shape",
    "is_global",
    "uses_motif",
    "uses_copy_tile_fill",
    "uses_correspondence",
    "perspective_is_identity",
    "candidate_rank_before_falsification",
    "candidate_rank_after_falsification",
    "binding_consistency_score",
]

CATEGORICAL_FEATURE_KEYS = [
    "task_family_hint",
    "template_type",
    "template_family",
    "binding_rule_type",
    "expected_family",
    "expected_output_shape_behavior",
    "global_or_local",
    "operator_signature",
    "selector_type",
    "source_generator",
    "source_perspective",
]


def _safe_mean(values: list[float]) -> float:
    return float(mean(values)) if values else 0.0


def _safe_std(values: list[float]) -> float:
    return float(pstdev(values)) if len(values) > 1 else 0.0


def _selector_type(hypothesis: HypothesisCandidate) -> str:
    if ":" in hypothesis.binding_rule_type:
        return hypothesis.binding_rule_type.split(":", 1)[1]
    first = hypothesis.operator_graph.nodes[0] if hypothesis.operator_graph.nodes else None
    if first is None:
        return "none"
    selector = first.params.get("selector")
    if isinstance(selector, dict):
        return str(selector.get("type", "unknown"))
    return "none"


def _operator_signature(hypothesis: HypothesisCandidate) -> str:
    signature = hypothesis.metadata.get("operator_signature")
    if signature:
        return str(signature)
    return "->".join(node.operator for node in hypothesis.operator_graph.nodes) or "empty"


def _binding_summary(bindings: list[BindingInference]) -> dict[str, float]:
    success_values = [1.0 if item.success else 0.0 for item in bindings]
    param_counts = [float(len(item.params)) for item in bindings]
    selected_counts = [float(item.diagnostics.get("selected_cell_count", 0.0)) for item in bindings]
    rule_shapes = {tuple(sorted(item.params.keys())) for item in bindings}
    return {
        "binding_success_fraction": _safe_mean(success_values),
        "binding_param_count_mean": _safe_mean(param_counts),
        "binding_param_count_std": _safe_std(param_counts),
        "binding_selected_cell_count_mean": _safe_mean(selected_counts),
        "binding_selected_cell_count_std": _safe_std(selected_counts),
        "binding_unique_rule_shapes": float(len(rule_shapes)),
    }


def make_hypothesis_feature_row(
    task: ArcTask,
    deltas: list[PairDeltaRecord],
    hypothesis: HypothesisCandidate,
    bindings: list[BindingInference],
) -> dict[str, Any]:
    summary = summarize_delta_set(deltas)
    pair_count = len(deltas)
    shape_delta_abs = [
        abs(delta.shape_delta[0]) + abs(delta.shape_delta[1])
        for delta in deltas
    ]
    first = hypothesis.operator_graph.nodes[0] if hypothesis.operator_graph.nodes else None
    operators = [node.operator for node in hypothesis.operator_graph.nodes]
    binding_features = _binding_summary(bindings)
    task_family_hint = classify_task_family(task)
    return {
        "task_id": task.task_id,
        "dataset": task.dataset,
        "task_split": task.split,
        "task_family_hint": task_family_hint,
        "pair_count": float(pair_count),
        "same_shape_fraction": float(summary.get("same_shape_fraction", 0.0)),
        "palette_change_fraction": float(summary.get("palette_change_fraction", 0.0)),
        "translation_fraction": float(summary.get("translation_fraction", 0.0)),
        "tile_fraction": float(summary.get("tile_fraction", 0.0)),
        "bbox_crop_fraction": float(summary.get("bbox_crop_fraction", 0.0)),
        "mean_changed_fraction": _safe_mean([float(delta.changed_fraction) for delta in deltas]),
        "mean_input_component_count": _safe_mean([float(delta.input_component_count) for delta in deltas]),
        "mean_output_component_count": _safe_mean([float(delta.output_component_count) for delta in deltas]),
        "shape_delta_abs_sum": _safe_mean([float(value) for value in shape_delta_abs]),
        "template_type": hypothesis.template_type,
        "template_family": hypothesis.template_family or hypothesis.expected_family,
        "binding_rule_type": hypothesis.binding_rule_type,
        "trace_id": hypothesis.trace_id,
        "expected_family": hypothesis.expected_family,
        "expected_output_shape_behavior": hypothesis.expected_output_shape_behavior,
        "global_or_local": hypothesis.global_or_local,
        "operator_signature": _operator_signature(hypothesis),
        "selector_type": _selector_type(hypothesis),
        "operator_len": float(len(hypothesis.operator_graph.nodes)),
        "composition_depth": float(max(0, len(hypothesis.operator_graph.nodes) - 1)),
        "free_param_count": float(sum(len(node.params) for node in hypothesis.operator_graph.nodes)),
        "proposal_score": float(hypothesis.proposal_score),
        "source_generator": hypothesis.source_generator,
        "source_perspective": hypothesis.source_perspective,
        "uses_binding": 0.0 if hypothesis.binding_rule_type == "static_params" else 1.0,
        "uses_subset_selector": 1.0 if "selector" in hypothesis.binding_rule_type else 0.0,
        "changes_output_shape": 1.0 if any(op in {"extract_nonzero_bbox", "crop_object_bbox", "resize_fill", "tile_pattern", "mask_tile_pattern"} for op in operators) else 0.0,
        "is_global": 0.0 if first and "selector" in first.params else 1.0,
        "uses_motif": 1.0 if any(op in {"tile_pattern", "mask_tile_pattern"} for op in operators) else 0.0,
        "uses_copy_tile_fill": 1.0 if any(op in {"copy", "tile_pattern", "mask_tile_pattern", "fill", "resize_fill"} for op in operators) else 0.0,
        "uses_correspondence": 1.0 if any(op in {"translate", "translate_mask"} for op in operators) else 0.0,
        "perspective_is_identity": 1.0 if hypothesis.source_perspective == "identity" else 0.0,
        "candidate_rank_before_falsification": float(hypothesis.metadata.get("candidate_rank_before_falsification", 0.0)),
        "candidate_rank_after_falsification": float(hypothesis.metadata.get("candidate_rank_after_falsification", 0.0)),
        "binding_consistency_score": float(hypothesis.metadata.get("binding_consistency_score", 0.0)),
        **binding_features,
    }


def classify_outcome_label(evaluation: HypothesisEvaluation) -> str:
    """Classify a hypothesis evaluation into a fine-grained outcome label.

    Near subtypes are resolved in priority order:
      near_color      → dominant color_mismatch (recolor family misses)
      near_local      → partial_local_match or wrong_parameter (translate/delete misses)
      near_composition→ composition ordering wrong
      near_shape      → output shape mismatch present
      near_repairable → repair actually helped (cross-cutting)
      near_generic    → near but no specific sub-pattern
    """
    dominant = str(evaluation.failure_summary.get("dominant_failure") or "")
    if evaluation.exact_consistency >= 1.0:
        return "exact_consistent"
    if evaluation.mean_pair_consistency >= 0.5:
        # Assign fine-grained near subtype
        if dominant == "color_mismatch":
            return "near_color"
        if dominant in {"partial_local_match", "wrong_parameter"}:
            return "near_local"
        if dominant == "composition_order_failure":
            return "near_composition"
        if evaluation.failure_summary.get("failure_histogram", {}).get("shape_mismatch", 0) > 0:
            return "near_shape"
        # repair_helped check must be done outside (requires best_repaired arg);
        # we use a sentinel here and handle it in enrich_with_targets
        return "near_generic"
    # Hard failures
    if dominant == "binding_failure":
        return "inconsistent_binding"
    if dominant == "shape_mismatch":
        return "inconsistent_output_shape"
    if dominant == "composition_order_failure":
        return "inconsistent_composition"
    if evaluation.cross_example_sharedness_score < 0.25 and evaluation.mean_pair_consistency < 0.1:
        return "junk_hypothesis"
    if dominant in {"wrong_transform_class", "wrong_parameter", "color_mismatch", "partial_local_match"}:
        return "inconsistent_transform"
    return "inconsistent_parse"


def classify_near_subtype(
    evaluation: HypothesisEvaluation,
    best_repaired_evaluation: HypothesisEvaluation | None,
) -> str:
    """Return fine-grained near subtype for a near-consistent evaluation.

    Incorporates repair outcome which is not available to classify_outcome_label.
    Returns 'not_near' or 'exact' if the row doesn't qualify as near.
    """
    if evaluation.exact_consistency >= 1.0:
        return "exact"
    if evaluation.mean_pair_consistency < 0.5:
        return "not_near"
    dominant = str(evaluation.failure_summary.get("dominant_failure") or "")
    if dominant == "color_mismatch":
        return "near_color"
    if dominant in {"partial_local_match", "wrong_parameter"}:
        return "near_local"
    if dominant == "composition_order_failure":
        return "near_composition"
    if evaluation.failure_summary.get("failure_histogram", {}).get("shape_mismatch", 0) > 0:
        return "near_shape"
    # Repair cross-cut: any near row where repair helped graduates to near_repairable
    if best_repaired_evaluation is not None:
        if (
            best_repaired_evaluation.mean_pair_consistency > evaluation.mean_pair_consistency
            or best_repaired_evaluation.exact_consistency > evaluation.exact_consistency
        ):
            return "near_repairable"
    return "near_generic"


def classify_failure_mode(evaluation: HypothesisEvaluation) -> str:
    outcome = classify_outcome_label(evaluation)
    mapping = {
        "exact_consistent": "exact",
        "near_color": "near_color",
        "near_local": "near_local",
        "near_composition": "near_composition",
        "near_shape": "near_shape",
        "near_repairable": "near_repairable",
        "near_generic": "near_generic",
        "inconsistent_parse": "parse",
        "inconsistent_binding": "binding",
        "inconsistent_transform": "transform",
        "inconsistent_composition": "composition",
        "inconsistent_output_shape": "output_shape",
        "junk_hypothesis": "junk",
    }
    return mapping.get(outcome, "parse")


def classify_repair_label(
    base_evaluation: HypothesisEvaluation,
    best_repaired_evaluation: HypothesisEvaluation | None,
) -> str:
    if best_repaired_evaluation is None:
        return "repair_not_attempted"
    improved = (
        best_repaired_evaluation.exact_consistency > base_evaluation.exact_consistency
        or best_repaired_evaluation.mean_pair_consistency > base_evaluation.mean_pair_consistency
        or best_repaired_evaluation.ranking_score > base_evaluation.ranking_score
    )
    return "repair_helped" if improved else "repair_failed"


def enrich_with_targets(
    row: dict[str, Any],
    evaluation: HypothesisEvaluation,
    best_repaired_evaluation: HypothesisEvaluation | None,
) -> dict[str, Any]:
    failing_pairs = [item for item in evaluation.pair_results if not item.exact]
    first_failing = min((item.pair_index for item in failing_pairs), default=-1)
    partial_overlap = _safe_mean([float(item.consistency) for item in evaluation.pair_results if not item.exact])
    repair_label = classify_repair_label(evaluation, best_repaired_evaluation)
    repair_attempted = 0 if best_repaired_evaluation is None else 1
    best_repair_exact = best_repaired_evaluation.exact_consistency if best_repaired_evaluation else evaluation.exact_consistency
    best_repair_pair = best_repaired_evaluation.mean_pair_consistency if best_repaired_evaluation else evaluation.mean_pair_consistency
    best_repair_rank = best_repaired_evaluation.ranking_score if best_repaired_evaluation else evaluation.ranking_score

    # Fine-grained outcome — promote near_generic to near_repairable if repair helped
    outcome_label = classify_outcome_label(evaluation)
    near_subtype = classify_near_subtype(evaluation, best_repaired_evaluation)
    if outcome_label == "near_generic" and near_subtype == "near_repairable":
        outcome_label = "near_repairable"

    # near_to_exact_score: continuous 0→1 proxy for how close to exact this candidate is.
    # Used as an additional regression target so the model can rank near→exact transitions.
    mpc = float(evaluation.mean_pair_consistency)
    if evaluation.exact_consistency >= 1.0:
        near_to_exact_score = 1.0
    elif near_subtype == "near_repairable" and float(best_repair_exact) >= 1.0:
        near_to_exact_score = 0.95   # repaired to exact
    elif near_subtype in {"near_color", "near_local"} and mpc >= 0.8:
        near_to_exact_score = 0.75   # close miss with known fix type
    elif mpc >= 0.9:
        near_to_exact_score = 0.70
    elif mpc >= 0.7:
        near_to_exact_score = 0.50
    elif mpc >= 0.5:
        near_to_exact_score = 0.30
    else:
        near_to_exact_score = 0.0

    return {
        **row,
        "outcome_label": outcome_label,
        "near_subtype": near_subtype,
        "failure_mode_label": classify_failure_mode(evaluation),
        "repair_label": repair_label,
        "repair_attempted": repair_attempted,
        "exact_consistency": float(evaluation.exact_consistency),
        "mean_pair_consistency": float(evaluation.mean_pair_consistency),
        "compactness": float(evaluation.compactness),
        "sharedness": float(evaluation.cross_example_sharedness_score),
        "falsification_score": float(evaluation.falsification_score),
        "ranking_score_before_repair": float(evaluation.ranking_score),
        "ranking_score_after_repair": float(best_repair_rank),
        "failing_pair_count": len(failing_pairs),
        "first_failing_pair_index": first_failing,
        "failing_pair_indices": [item.pair_index for item in failing_pairs],
        "dominant_failure": evaluation.failure_summary.get("dominant_failure", "exact"),
        "failure_histogram": evaluation.failure_summary.get("failure_histogram", {}),
        "binding_diagnostics": evaluation.failure_summary.get("binding_diagnostics", []),
        "binding_success_fraction": float(evaluation.failure_summary.get("binding_success_fraction", 0.0)),
        "binding_consistency_score": float(evaluation.failure_summary.get("binding_consistency_score", 0.0)),
        "output_shape_mismatch": int(evaluation.failure_summary.get("failure_histogram", {}).get("shape_mismatch", 0) > 0),
        "partial_overlap_score": partial_overlap,
        "best_repair_exact_consistency": float(best_repair_exact),
        "best_repair_mean_pair_consistency": float(best_repair_pair),
        "repair_score_delta": float(best_repair_rank - evaluation.ranking_score),
        "near_to_exact_score": near_to_exact_score,
        "exact_consistent_flag": int(evaluation.exact_consistency >= 1.0),
        "near_consistent_flag": int(evaluation.mean_pair_consistency >= 0.5),
        "junk_hypothesis_flag": int(outcome_label == "junk_hypothesis"),
    }


def build_feature_spec(rows: list[dict[str, Any]]) -> dict[str, Any]:
    categorical_vocab: dict[str, list[str]] = {}
    for key in CATEGORICAL_FEATURE_KEYS:
        vocab = sorted({str(row.get(key, "unknown")) for row in rows} | {"unknown"})
        categorical_vocab[key] = vocab
    numeric_stats: dict[str, dict[str, float]] = {}
    for key in NUMERIC_FEATURE_KEYS:
        values = [float(row.get(key, 0.0)) for row in rows]
        mu = _safe_mean(values)
        sigma = _safe_std(values)
        numeric_stats[key] = {"mean": mu, "std": sigma if sigma > 1e-8 else 1.0}
    return {
        "numeric_keys": list(NUMERIC_FEATURE_KEYS),
        "categorical_keys": list(CATEGORICAL_FEATURE_KEYS),
        "categorical_vocab": categorical_vocab,
        "numeric_stats": numeric_stats,
        "outcome_labels": list(OUTCOME_LABELS),
        "failure_mode_labels": list(FAILURE_MODE_LABELS),
        "repair_labels": list(REPAIR_LABELS),
    }


def vectorize_feature_row(row: dict[str, Any], feature_spec: dict[str, Any]) -> list[float]:
    vector: list[float] = []
    for key in feature_spec["numeric_keys"]:
        value = float(row.get(key, 0.0))
        stats = feature_spec["numeric_stats"][key]
        vector.append((value - float(stats["mean"])) / float(stats["std"]))
    for key in feature_spec["categorical_keys"]:
        value = str(row.get(key, "unknown"))
        vocab = feature_spec["categorical_vocab"][key]
        vector.extend(1.0 if token == value else 0.0 for token in vocab)
    return vector


def feature_importance_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    family_hist = Counter(str(row.get("task_family_hint", "unknown")) for row in rows)
    template_hist = Counter(str(row.get("template_type", "unknown")) for row in rows)
    outcome_hist = Counter(str(row.get("outcome_label", "unknown")) for row in rows)
    return {
        "family_histogram": dict(family_hist),
        "template_histogram": dict(template_hist),
        "outcome_histogram": dict(outcome_hist),
        "rows": len(rows),
    }
