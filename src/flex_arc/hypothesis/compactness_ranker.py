from __future__ import annotations

from typing import Any

from flex_arc.hypothesis.types import HypothesisEvaluation


def score_hypothesis_evaluation(evaluation: HypothesisEvaluation, config: dict[str, Any] | None = None) -> float:
    cfg = config or {}
    exact_weight = float(cfg.get("exact_weight", 100.0))
    consistency_weight = float(cfg.get("consistency_weight", 10.0))
    compactness_weight = float(cfg.get("compactness_weight", 1.0))
    sharedness_weight = float(cfg.get("sharedness_weight", 2.0))
    repair_penalty = float(cfg.get("repair_penalty", 0.5))
    free_param_penalty = float(cfg.get("free_param_penalty", 0.05))
    anti_copy_penalty = float(cfg.get("anti_copy_penalty", 2.0))
    anti_fallback_penalty = float(cfg.get("anti_fallback_penalty", 2.0))

    operator_len = len(evaluation.hypothesis.operator_graph.nodes)
    free_params = sum(len(node.params) for node in evaluation.hypothesis.operator_graph.nodes)
    trace_id = evaluation.hypothesis.trace_id
    score = (
        exact_weight * evaluation.exact_consistency
        + consistency_weight * evaluation.mean_pair_consistency
        + compactness_weight * evaluation.compactness
        + sharedness_weight * evaluation.cross_example_sharedness_score
        - repair_penalty * len(evaluation.repair_history)
        - free_param_penalty * free_params
        - 0.1 * max(0, operator_len - 1)
        - (anti_copy_penalty if "copy" in trace_id else 0.0)
        - (anti_fallback_penalty if "fallback" in trace_id else 0.0)
    )
    return score


def rank_hypothesis_evaluations(
    evaluations: list[HypothesisEvaluation],
    config: dict[str, Any] | None = None,
) -> list[HypothesisEvaluation]:
    ranked = []
    for evaluation in evaluations:
        ranked.append(
            HypothesisEvaluation(
                hypothesis=evaluation.hypothesis,
                bindings=evaluation.bindings,
                pair_results=evaluation.pair_results,
                exact_consistency=evaluation.exact_consistency,
                mean_pair_consistency=evaluation.mean_pair_consistency,
                falsification_score=evaluation.falsification_score,
                compactness=evaluation.compactness,
                cross_example_sharedness_score=evaluation.cross_example_sharedness_score,
                failure_summary=evaluation.failure_summary,
                repair_history=evaluation.repair_history,
                ranking_score=score_hypothesis_evaluation(evaluation, config),
                test_predictions=evaluation.test_predictions,
            )
        )
    return sorted(
        ranked,
        key=lambda item: (item.exact_consistency, item.mean_pair_consistency, item.ranking_score),
        reverse=True,
    )
