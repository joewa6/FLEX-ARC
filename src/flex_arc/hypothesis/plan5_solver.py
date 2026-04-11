from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from flex_arc.consistency.types import CandidateExplanation, ConsistencyResult
from flex_arc.data.types import ArcTask
from flex_arc.hypothesis.compactness_ranker import rank_hypothesis_evaluations
from flex_arc.hypothesis.falsification_engine import falsify_hypothesis
from flex_arc.hypothesis.hypothesis_proposer import collect_task_hypotheses
from flex_arc.hypothesis.prior_inference import score_hypotheses_with_prior
from flex_arc.hypothesis.hypothesis_repair import propose_repairs
from flex_arc.hypothesis.pair_delta_encoder import encode_task_deltas
from flex_arc.hypothesis.types import HypothesisCandidate, HypothesisEvaluation
from flex_arc.search.types import SearchResult
from flex_arc.traces.types import TraceGraph, TraceNode


@dataclass(frozen=True)
class Plan5SearchArtifacts:
    result: SearchResult
    pair_deltas: list[dict[str, Any]]
    candidate_rows: list[dict[str, Any]]
    search_rows: list[dict[str, Any]]
    memory_updates: list[dict[str, Any]] = field(default_factory=list)
    ranked_rows: list[dict[str, Any]] = field(default_factory=list)
    prior_usage_rows: list[dict[str, Any]] = field(default_factory=list)
    falsification_summary: dict[str, Any] = field(default_factory=dict)
    repair_summary: dict[str, Any] = field(default_factory=dict)
    teacher_candidates_raw: list[dict[str, Any]] = field(default_factory=list)
    teacher_candidates_deduped: list[dict[str, Any]] = field(default_factory=list)
    teacher_candidates_ranked: list[dict[str, Any]] = field(default_factory=list)
    novelty_summary: dict[str, Any] = field(default_factory=dict)
    source_mix: dict[str, Any] = field(default_factory=dict)
    family_mix: dict[str, Any] = field(default_factory=dict)


def _repair_priority(
    evaluation: HypothesisEvaluation,
    prior_inference_map: dict[str, Any],
) -> tuple[float, float, float, float]:
    prior_row = prior_inference_map.get(evaluation.hypothesis.hypothesis_id, {})
    dominant = str(evaluation.failure_summary.get("dominant_failure") or "")
    template_type = str(evaluation.hypothesis.template_type or "")
    targeted_bonus = 0.0
    if dominant == "wrong_parameter" and template_type == "constant_fill":
        targeted_bonus = 2.0
    elif dominant == "color_mismatch" and template_type == "reflect_rotate":
        targeted_bonus = 1.5
    near_to_exact = float(prior_row.get("regression_predictions", {}).get("near_to_exact_score", 0.0))
    repair_helped = float(prior_row.get("repair_probabilities", {}).get("repair_helped", 0.0))
    return (
        targeted_bonus,
        near_to_exact + repair_helped + evaluation.mean_pair_consistency,
        evaluation.exact_consistency,
        evaluation.cross_example_sharedness_score,
    )


def _evaluation_to_explanation(task: ArcTask, evaluation: HypothesisEvaluation, candidate_index: int) -> CandidateExplanation:
    consistency = ConsistencyResult(
        exact_train_consistency=evaluation.exact_consistency,
        compactness=evaluation.compactness,
        robustness=evaluation.cross_example_sharedness_score,
        failures=[item.to_dict() for item in evaluation.pair_results if item.failure_type],
        ranking_score=evaluation.ranking_score,
        failure_reason=evaluation.failure_summary.get("dominant_failure"),
    )
    return CandidateExplanation(
        candidate_id=f"{task.task_id}:plan5:{candidate_index}",
        task_id=task.task_id,
        parse_id="task_level",
        schema_id=evaluation.hypothesis.template_type,
        trace_id=evaluation.hypothesis.trace_id,
        trace=evaluation.hypothesis.operator_graph,
        train_predictions=[item.predicted for item in evaluation.pair_results],
        test_predictions=evaluation.test_predictions,
        consistency=consistency,
        compactness=evaluation.compactness,
        failure_reason=consistency.failure_reason,
        params={"bindings": [binding.to_dict() for binding in evaluation.bindings]},
        metadata={
            "candidate_source": "plan5_hypothesis",
            "template_type": evaluation.hypothesis.template_type,
            "template_family": evaluation.hypothesis.template_family or evaluation.hypothesis.expected_family,
            "binding_rule_type": evaluation.hypothesis.binding_rule_type,
            "binding_params": evaluation.hypothesis.binding_params,
            "expected_family": evaluation.hypothesis.expected_family,
            "global_or_local": evaluation.hypothesis.global_or_local,
            "expected_output_shape_behavior": evaluation.hypothesis.expected_output_shape_behavior,
            "uses_object_correspondence": evaluation.hypothesis.uses_object_correspondence,
            "uses_subset_selection": evaluation.hypothesis.uses_subset_selection,
            "uses_motif_extraction": evaluation.hypothesis.uses_motif_extraction,
            "source_generator": evaluation.hypothesis.source_generator,
            "source_perspective": evaluation.hypothesis.source_perspective,
            "proposal_score": evaluation.hypothesis.proposal_score,
            "supporting_evidence": evaluation.hypothesis.supporting_evidence,
            "source_fragments": evaluation.hypothesis.source_fragments,
            "repair_history": [repair.to_dict() for repair in evaluation.repair_history],
            "cross_example_sharedness_score": evaluation.cross_example_sharedness_score,
            "pair_diagnostics": evaluation.failure_summary,
        },
        score=evaluation.ranking_score,
    )


def _fallback_copy_hypothesis(task: ArcTask) -> HypothesisCandidate:
    return HypothesisCandidate(
        hypothesis_id=f"{task.task_id}:identity:copy",
        task_id=task.task_id,
        template_type="identity",
        binding_rule_type="static_params",
        operator_graph=TraceGraph([TraceNode("n0", "copy", {})], score=0.0),
        trace_id="copy",
        expected_family="identity",
        proposal_score=0.0,
    )


def run_plan5_solver(task: ArcTask, config: dict[str, Any]) -> Plan5SearchArtifacts:
    hypothesis_cfg = config.get("hypothesis", {})
    max_hypotheses = int(hypothesis_cfg.get("max_hypotheses", config.get("search", {}).get("max_steps", 80)))
    repair_budget = int(hypothesis_cfg.get("repair_budget", 3))
    deltas = encode_task_deltas(task, max_candidate_parses=int(config.get("model", {}).get("max_candidate_parses", 4)))
    proposal_collection = collect_task_hypotheses(task, deltas, config)
    hypotheses = proposal_collection.hypotheses[:max_hypotheses]
    if not hypotheses:
        hypotheses = [_fallback_copy_hypothesis(task)]
    teacher_collection = proposal_collection.teacher_collection
    prior_usage_rows: list[dict[str, Any]] = []
    prior_inference_map: dict[str, Any] = {}   # full inference rows — kept alive beyond prior_map reassignment
    if bool(hypothesis_cfg.get("use_learned_prior", False)) and hypothesis_cfg.get("prior_model_path"):
        prior_rows = score_hypotheses_with_prior(task, deltas, hypotheses, hypothesis_cfg["prior_model_path"])
        prior_map = {row["hypothesis_id"]: row for row in prior_rows}
        prior_inference_map = prior_map
        prior_rank_weight = float(hypothesis_cfg.get("prior_rank_weight", 2.0))
        # Pruning thresholds — default to conservative values that actually prune
        # prior_prune_threshold: drop candidates whose survival_prob is below this (0.0 = disabled)
        prior_prune_threshold = float(hypothesis_cfg.get("prior_prune_threshold", 0.0))
        # prior_exact_prune_threshold: drop candidates whose exact_probability is below this
        # (0.05 means: prune candidates the model is very confident will never be exact)
        prior_exact_prune_threshold = float(hypothesis_cfg.get("prior_exact_prune_threshold", 0.0))
        prior_junk_threshold = float(hypothesis_cfg.get("prior_junk_threshold", 0.95))
        prior_min_keep = int(hypothesis_cfg.get("prior_min_keep", min(8, max_hypotheses)))
        ranked_hypotheses = sorted(
            hypotheses,
            key=lambda item: (
                item.proposal_score + prior_rank_weight * prior_map[item.hypothesis_id]["prior_score"],
                prior_map[item.hypothesis_id].get("exact_probability", prior_map[item.hypothesis_id]["survival_probability"]),
            ),
            reverse=True,
        )
        kept: list[HypothesisCandidate] = []
        for original_rank, hypothesis in enumerate(ranked_hypotheses, start=1):
            prior_row = prior_map[hypothesis.hypothesis_id]
            junk_probability = float(prior_row["failure_probabilities"].get("junk", 0.0))
            exact_probability = float(prior_row.get("exact_probability", prior_row["survival_probability"]))
            # Pruning: a candidate is dropped if it exceeds min_keep AND is below the threshold
            # We check both survival (broad) and exact (sharp) thresholds independently
            pruned = (
                original_rank > prior_min_keep
                and (
                    # Survival-based prune: requires junk confirmation (conservative)
                    (prior_prune_threshold > 0.0 and float(prior_row["survival_probability"]) < prior_prune_threshold and junk_probability >= prior_junk_threshold)
                    # Exact-based prune: does NOT require junk threshold — exact_probability alone is
                    # the sharpest signal from the 1000-epoch model (0.999 exact vs 0.013 near)
                    or (prior_exact_prune_threshold > 0.0 and exact_probability < prior_exact_prune_threshold)
                )
            )
            prior_usage_rows.append(
                {
                    "task_id": task.task_id,
                    "hypothesis_id": hypothesis.hypothesis_id,
                    "trace_id": hypothesis.trace_id,
                    "template_type": hypothesis.template_type,
                    "original_proposal_score": hypothesis.proposal_score,
                    "survival_probability": prior_row["survival_probability"],
                    "exact_probability": exact_probability,
                    "junk_probability": junk_probability,
                    "repair_helped_probability": float(prior_row["repair_probabilities"].get("repair_helped", 0.0)),
                    "prior_score": prior_row["prior_score"],
                    "pruned": pruned,
                    "rank_after_prior": original_rank,
                }
            )
            if not pruned:
                kept.append(hypothesis)
        hypotheses = kept[:max_hypotheses]
    evaluations: list[HypothesisEvaluation] = []
    search_rows: list[dict[str, Any]] = []
    prior_map = {row["hypothesis_id"]: row for row in prior_usage_rows}
    # If the prior is active and ranked the candidates, optionally cap evaluation to
    # the top-K by prior score (saves compute and forces the prior to actually matter).
    prior_eval_budget = int(hypothesis_cfg.get("prior_eval_budget", 0))
    if prior_eval_budget > 0 and prior_usage_rows:
        hypotheses = hypotheses[:prior_eval_budget]
    # Early-exit flag: stop evaluating once an exact-consistent hypothesis is found.
    # Only active when the prior has reranked candidates (otherwise exact may not be near the top).
    prior_early_exit = bool(hypothesis_cfg.get("prior_early_exit", False)) and bool(prior_usage_rows)
    found_exact = False
    for idx, hypothesis in enumerate(hypotheses, start=1):
        if found_exact:
            break
        prior_row = prior_map.get(hypothesis.hypothesis_id, {})
        try:
            evaluation = falsify_hypothesis(task, hypothesis)
        except Exception as exc:
            search_rows.append(
                {
                    "task_id": task.task_id,
                    "step": idx,
                    "hypothesis_id": hypothesis.hypothesis_id,
                    "template_type": hypothesis.template_type,
                    "binding_rule_type": hypothesis.binding_rule_type,
                    "trace_id": hypothesis.trace_id,
                    "proposal_score": hypothesis.proposal_score,
                    "source_generator": hypothesis.source_generator,
                    "source_perspective": hypothesis.source_perspective,
                    "exact_train_consistency": 0.0,
                    "mean_pair_consistency": 0.0,
                    "dominant_failure": "execution_error",
                    "cross_example_sharedness_score": 0.0,
                    "prior_survival_probability": prior_row.get("survival_probability"),
                    "prior_score": prior_row.get("prior_score"),
                    "prior_repair_helped_probability": prior_row.get("repair_helped_probability"),
                    "repair_history": [],
                    "execution_error": type(exc).__name__,
                }
            )
            continue
        evaluations.append(evaluation)
        if prior_early_exit and evaluation.exact_consistency >= 1.0:
            found_exact = True
        search_rows.append(
            {
                "task_id": task.task_id,
                "step": idx,
                "hypothesis_id": hypothesis.hypothesis_id,
                "template_type": hypothesis.template_type,
                "binding_rule_type": hypothesis.binding_rule_type,
                "trace_id": hypothesis.trace_id,
                "proposal_score": hypothesis.proposal_score,
                "source_generator": hypothesis.source_generator,
                "source_perspective": hypothesis.source_perspective,
                "exact_train_consistency": evaluation.exact_consistency,
                "mean_pair_consistency": evaluation.mean_pair_consistency,
                "dominant_failure": evaluation.failure_summary.get("dominant_failure"),
                "cross_example_sharedness_score": evaluation.cross_example_sharedness_score,
                "prior_survival_probability": prior_row.get("survival_probability"),
                "prior_score": prior_row.get("prior_score"),
                "prior_repair_helped_probability": prior_row.get("repair_helped_probability"),
                "repair_history": [],
            }
        )
    if bool(config.get("controller", {}).get("repair_enabled", True)):
        repair_candidates = sorted(
            evaluations,
            key=lambda item: _repair_priority(item, prior_inference_map),
            reverse=True,
        )
        for evaluation in repair_candidates[: int(hypothesis_cfg.get("repair_probe_count", 6))]:
            if evaluation.exact_consistency >= 1.0:
                continue
            for repaired_hypothesis, repair_record in propose_repairs(task, evaluation, deltas, config, budget=repair_budget):
                try:
                    repaired_eval = falsify_hypothesis(task, repaired_hypothesis)
                except Exception:
                    continue
                repaired_eval = HypothesisEvaluation(
                    hypothesis=repaired_eval.hypothesis,
                    bindings=repaired_eval.bindings,
                    pair_results=repaired_eval.pair_results,
                    exact_consistency=repaired_eval.exact_consistency,
                    mean_pair_consistency=repaired_eval.mean_pair_consistency,
                    falsification_score=repaired_eval.falsification_score,
                    compactness=repaired_eval.compactness,
                    cross_example_sharedness_score=repaired_eval.cross_example_sharedness_score,
                    failure_summary=repaired_eval.failure_summary,
                    repair_history=[*evaluation.repair_history, repair_record],
                    ranking_score=repaired_eval.ranking_score,
                    test_predictions=repaired_eval.test_predictions,
                )
                evaluations.append(repaired_eval)
                search_rows.append(
                    {
                        "task_id": task.task_id,
                        "step": len(search_rows) + 1,
                        "hypothesis_id": repaired_hypothesis.hypothesis_id,
                        "template_type": repaired_hypothesis.template_type,
                        "binding_rule_type": repaired_hypothesis.binding_rule_type,
                        "trace_id": repaired_hypothesis.trace_id,
                        "proposal_score": repaired_hypothesis.proposal_score,
                        "source_generator": repaired_hypothesis.source_generator,
                        "source_perspective": repaired_hypothesis.source_perspective,
                        "exact_train_consistency": repaired_eval.exact_consistency,
                        "mean_pair_consistency": repaired_eval.mean_pair_consistency,
                        "dominant_failure": repaired_eval.failure_summary.get("dominant_failure"),
                        "cross_example_sharedness_score": repaired_eval.cross_example_sharedness_score,
                        "prior_survival_probability": None,
                        "prior_score": None,
                        "prior_repair_helped_probability": None,
                        "repair_history": [repair_record.to_dict()],
                    }
                )
    if not evaluations:
        fallback = _fallback_copy_hypothesis(task)
        fallback_eval = falsify_hypothesis(task, fallback)
        evaluations.append(fallback_eval)
        search_rows.append(
            {
                "task_id": task.task_id,
                "step": len(search_rows) + 1,
                "hypothesis_id": fallback.hypothesis_id,
                "template_type": fallback.template_type,
                "binding_rule_type": fallback.binding_rule_type,
                "trace_id": fallback.trace_id,
                "proposal_score": fallback.proposal_score,
                "source_generator": fallback.source_generator,
                "source_perspective": fallback.source_perspective,
                "exact_train_consistency": fallback_eval.exact_consistency,
                "mean_pair_consistency": fallback_eval.mean_pair_consistency,
                "dominant_failure": fallback_eval.failure_summary.get("dominant_failure"),
                "cross_example_sharedness_score": fallback_eval.cross_example_sharedness_score,
                "prior_survival_probability": None,
                "prior_score": None,
                "prior_repair_helped_probability": None,
                "repair_history": [],
            }
        )
    ranked = rank_hypothesis_evaluations(evaluations, hypothesis_cfg)
    best = ranked[0]
    candidate_rows = [_evaluation_to_explanation(task, item, idx).to_dict() for idx, item in enumerate(ranked[: int(config.get("search", {}).get("beam_width", 5))])]
    ranked_rows = [
        {
            "task_id": task.task_id,
            "rank": idx + 1,
            "hypothesis_id": item.hypothesis.hypothesis_id,
            "template_type": item.hypothesis.template_type,
            "trace_id": item.hypothesis.trace_id,
            "source_generator": item.hypothesis.source_generator,
            "source_perspective": item.hypothesis.source_perspective,
            "exact_train_consistency": item.exact_consistency,
            "mean_pair_consistency": item.mean_pair_consistency,
            "ranking_score": item.ranking_score,
            "dominant_failure": item.failure_summary.get("dominant_failure"),
            "repair_count": len(item.repair_history),
        }
        for idx, item in enumerate(ranked)
    ]
    explanation = _evaluation_to_explanation(task, best, 0)
    stopped_reason = "exact_consistency" if best.exact_consistency >= 1.0 else "hypothesis_budget_exhausted"
    return Plan5SearchArtifacts(
        result=SearchResult(explanation, explanation.consistency, len(search_rows), stopped_reason),
        pair_deltas=[delta.to_dict() for delta in deltas],
        candidate_rows=candidate_rows,
        search_rows=search_rows,
        memory_updates=[],
        ranked_rows=ranked_rows,
        prior_usage_rows=prior_usage_rows,
        falsification_summary={
            "task_id": task.task_id,
            "hypotheses_evaluated": len(search_rows),
            "exact_hypothesis_recall": int(any(item.exact_consistency >= 1.0 for item in ranked)),
            "best_exact_train_consistency": best.exact_consistency,
            "best_mean_pair_consistency": best.mean_pair_consistency,
            "junk_hypothesis_count": sum(
                int(item.exact_consistency == 0.0 and item.cross_example_sharedness_score < 0.5)
                for item in ranked
            ),
            "generator_sources": {
                source: sum(int(item.hypothesis.source_generator == source) for item in ranked)
                for source in sorted({item.hypothesis.source_generator for item in ranked})
            },
            "perspectives_used": sorted({item.hypothesis.source_perspective for item in ranked}),
        },
        repair_summary={
            "task_id": task.task_id,
            "repair_attempt_count": sum(len(item.repair_history) for item in ranked),
            "repaired_candidate_count": sum(int(bool(item.repair_history)) for item in ranked),
            "repair_success_count": sum(
                int(bool(item.repair_history) and (item.exact_consistency > 0.0 or item.mean_pair_consistency > 0.5))
                for item in ranked
            ),
        },
        teacher_candidates_raw=[] if teacher_collection is None else teacher_collection.raw_rows,
        teacher_candidates_deduped=[] if teacher_collection is None else teacher_collection.deduped_rows,
        teacher_candidates_ranked=[] if teacher_collection is None else teacher_collection.ranked_rows,
        novelty_summary={} if teacher_collection is None else teacher_collection.novelty_summary,
        source_mix={} if teacher_collection is None else teacher_collection.source_mix,
        family_mix={} if teacher_collection is None else teacher_collection.family_mix,
    )
