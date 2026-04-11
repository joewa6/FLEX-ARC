from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flex_arc.data.loader import load_tasks
from flex_arc.hypothesis.binding_rule_inferer import infer_bindings_for_hypothesis
from flex_arc.hypothesis.compactness_ranker import score_hypothesis_evaluation
from flex_arc.hypothesis.falsification_engine import falsify_hypothesis
from flex_arc.hypothesis.hypothesis_proposer import propose_task_hypotheses
from flex_arc.hypothesis.hypothesis_repair import propose_repairs
from flex_arc.hypothesis.pair_delta_encoder import encode_task_deltas
from flex_arc.hypothesis.prior_features import enrich_with_targets, feature_importance_summary, make_hypothesis_feature_row
from flex_arc.synthetic.weak_family_tasks import make_weak_family_synthetic_tasks
from flex_arc.utils.logging import make_run_dir
from flex_arc.utils.serialization import write_json, write_jsonl


@dataclass(frozen=True)
class FalsificationDatasetResult:
    run_dir: Path
    candidates_path: Path


def _row_priority(row: dict[str, Any]) -> tuple[float, float, float]:
    outcome = str(row.get("outcome_label", ""))
    if outcome == "exact_consistent":
        outcome_score = 3.0
    elif outcome == "near_consistent":
        outcome_score = 2.0
    elif outcome == "inconsistent_output_shape":
        outcome_score = 1.0
    else:
        outcome_score = 0.0
    return (
        outcome_score,
        float(row.get("mean_pair_consistency", 0.0)),
        float(row.get("proposal_score", 0.0)),
    )


def _balance_rows(rows: list[dict[str, Any]], hypothesis_cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not bool(hypothesis_cfg.get("balance_family_sampling", True)):
        return rows, {"enabled": False, "raw_rows": len(rows), "balanced_rows": len(rows)}
    family_cap = int(hypothesis_cfg.get("family_target_rows", 48))
    template_cap = int(hypothesis_cfg.get("template_cap_per_family", 24))
    exact_keep_all = bool(hypothesis_cfg.get("balance_keep_all_exact", True))
    weak_families = set(hypothesis_cfg.get("weak_families", ["crop_like", "recolor_like", "translate_like", "tile_like", "delete_or_isolate_like", "constant_fill_like"]))
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("task_family_hint", "unknown"))].append(row)
    balanced: list[dict[str, Any]] = []
    family_counts: dict[str, int] = {}
    template_counts: dict[str, dict[str, int]] = {}
    for family, items in grouped.items():
        exact_rows = [row for row in items if row.get("outcome_label") == "exact_consistent"]
        non_exact = [row for row in items if row.get("outcome_label") != "exact_consistent"]
        selected: list[dict[str, Any]] = list(exact_rows) if exact_keep_all else []
        per_template: dict[str, int] = Counter(str(row.get("template_type", "unknown")) for row in selected)
        target = family_cap * (2 if family in weak_families else 1)
        for row in sorted(non_exact, key=_row_priority, reverse=True):
            if len(selected) >= max(target, len(selected)):
                break
            template = str(row.get("template_type", "unknown"))
            if per_template[template] >= template_cap:
                continue
            selected.append(row)
            per_template[template] += 1
            if len(selected) >= target:
                break
        balanced.extend(selected)
        family_counts[family] = len(selected)
        template_counts[family] = dict(per_template)
    return balanced, {
        "enabled": True,
        "raw_rows": len(rows),
        "balanced_rows": len(balanced),
        "family_counts": family_counts,
        "template_counts": template_counts,
        "family_target_rows": family_cap,
        "template_cap_per_family": template_cap,
        "weak_families": sorted(weak_families),
    }


def _load_dataset_tasks(config: dict[str, Any]) -> tuple[list[Any], dict[str, int]]:
    data_cfg = config.get("data", {})
    hypothesis_cfg = config.get("hypothesis", {})
    tasks = load_tasks(
        data_cfg.get("dataset", "arc_agi_1"),
        data_cfg.get("eval_split", "train"),
        data_cfg.get("processed_root", "data/processed"),
        limit=data_cfg.get("debug_limit"),
    )
    synthetic_limit = hypothesis_cfg.get("synthetic_task_limit", 0)
    synthetic_tasks = make_weak_family_synthetic_tasks(limit=int(synthetic_limit)) if int(synthetic_limit) > 0 else []
    return [*tasks, *synthetic_tasks], {"real_tasks": len(tasks), "synthetic_tasks": len(synthetic_tasks)}


def build_falsification_dataset(config: dict[str, Any]) -> FalsificationDatasetResult:
    hypothesis_cfg = config.get("hypothesis", {})
    run_cfg = config.get("run", {})
    out_root = Path(hypothesis_cfg.get("dataset_output_dir", "outputs/hypothesis_datasets"))
    run_dir = make_run_dir(out_root, hypothesis_cfg.get("dataset_name", run_cfg.get("name", "plan5b_dataset")))
    tasks, task_mix = _load_dataset_tasks(config)
    candidate_budget = int(hypothesis_cfg.get("collect_candidate_budget", hypothesis_cfg.get("max_hypotheses", 80)))
    repair_budget = int(hypothesis_cfg.get("repair_budget", 3))
    repair_probe_count = int(hypothesis_cfg.get("repair_probe_count", 6))
    rows: list[dict[str, Any]] = []
    family_stats: dict[str, Counter[str]] = defaultdict(Counter)
    failure_hist = Counter()
    repair_hist = Counter()
    for task in tasks:
        deltas = encode_task_deltas(task, max_candidate_parses=int(config.get("model", {}).get("max_candidate_parses", 4)))
        hypotheses = propose_task_hypotheses(task, deltas, config)[:candidate_budget]
        evaluations = []
        for candidate_rank, hypothesis in enumerate(hypotheses, start=1):
            bindings = infer_bindings_for_hypothesis(task, hypothesis)
            evaluation = falsify_hypothesis(task, hypothesis)
            evaluation = type(evaluation)(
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
                ranking_score=score_hypothesis_evaluation(evaluation, hypothesis_cfg),
                test_predictions=evaluation.test_predictions,
            )
            base_row = make_hypothesis_feature_row(task, deltas, hypothesis, bindings)
            base_row["candidate_rank_before_falsification"] = float(candidate_rank)
            base_row["binding_consistency_score"] = float(evaluation.failure_summary.get("binding_consistency_score", 0.0))
            base_row["source_generator"] = hypothesis.source_generator
            base_row["source_perspective"] = hypothesis.source_perspective
            base_row["weak_family_hint"] = str(hypothesis.expected_family)
            base_row["perspective_metadata"] = {
                "source_perspective": hypothesis.source_perspective,
                "generator": hypothesis.source_generator,
            }
            evaluations.append((hypothesis, bindings, evaluation, base_row, candidate_rank))
        ranked_evaluations = sorted(
            evaluations,
            key=lambda item: (item[2].ranking_score, item[2].exact_consistency, item[2].mean_pair_consistency),
            reverse=True,
        )
        post_rank = {item[0].hypothesis_id: idx for idx, item in enumerate(ranked_evaluations, start=1)}
        repair_candidates = sorted(
            evaluations,
            key=lambda item: (item[2].mean_pair_consistency, item[2].exact_consistency),
            reverse=True,
        )[:repair_probe_count]
        repair_best: dict[str, Any] = {}
        for hypothesis, _, evaluation, _, _ in repair_candidates:
            best_eval = None
            for repaired_hypothesis, repair_record in propose_repairs(task, evaluation, deltas, config, budget=repair_budget):
                repaired_eval = falsify_hypothesis(task, repaired_hypothesis)
                repaired_eval = type(repaired_eval)(
                    hypothesis=repaired_eval.hypothesis,
                    bindings=repaired_eval.bindings,
                    pair_results=repaired_eval.pair_results,
                    exact_consistency=repaired_eval.exact_consistency,
                    mean_pair_consistency=repaired_eval.mean_pair_consistency,
                    falsification_score=repaired_eval.falsification_score,
                    compactness=repaired_eval.compactness,
                    cross_example_sharedness_score=repaired_eval.cross_example_sharedness_score,
                    failure_summary=repaired_eval.failure_summary,
                    repair_history=[repair_record],
                    ranking_score=score_hypothesis_evaluation(repaired_eval, hypothesis_cfg),
                    test_predictions=repaired_eval.test_predictions,
                )
                if best_eval is None or (
                    repaired_eval.exact_consistency,
                    repaired_eval.mean_pair_consistency,
                    repaired_eval.ranking_score,
                ) > (
                    best_eval.exact_consistency,
                    best_eval.mean_pair_consistency,
                    best_eval.ranking_score,
                ):
                    best_eval = repaired_eval
            if best_eval is not None:
                repair_best[hypothesis.hypothesis_id] = best_eval
        for hypothesis, bindings, evaluation, base_row, candidate_rank in evaluations:
            best_repaired = repair_best.get(hypothesis.hypothesis_id)
            base_row["candidate_rank_before_falsification"] = float(candidate_rank)
            base_row["candidate_rank_after_falsification"] = float(post_rank.get(hypothesis.hypothesis_id, candidate_rank))
            base_row["generator_source"] = hypothesis.source_generator
            base_row["generator_perspective"] = hypothesis.source_perspective
            base_row["binding_features"] = {
                "binding_rule_type": hypothesis.binding_rule_type,
                "binding_params": hypothesis.binding_params,
                "binding_success_fraction": evaluation.failure_summary.get("binding_success_fraction", 0.0),
            }
            row = enrich_with_targets(base_row, evaluation, best_repaired)
            rows.append(row)
            family_stats[row["task_family_hint"]][row["outcome_label"]] += 1
            failure_hist[row["failure_mode_label"]] += 1
            repair_hist[row["repair_label"]] += 1
    balanced_rows, balance_summary = _balance_rows(rows, hypothesis_cfg)
    candidates_path = run_dir / "candidates.jsonl"
    write_jsonl(candidates_path, balanced_rows)
    write_json(
        run_dir / "summary.json",
        {
            "rows": len(balanced_rows),
            "raw_rows": len(rows),
            "tasks": len(tasks),
            "task_mix": task_mix,
            "candidate_budget": candidate_budget,
            "repair_probe_count": repair_probe_count,
            "feature_summary": feature_importance_summary(balanced_rows),
            "balance_summary": balance_summary,
            "generator_histogram": dict(Counter(str(row.get("source_generator", "unknown")) for row in balanced_rows)),
            "perspective_histogram": dict(Counter(str(row.get("source_perspective", "identity")) for row in balanced_rows)),
        },
    )
    balanced_family_stats: dict[str, Counter[str]] = defaultdict(Counter)
    balanced_failure_hist = Counter()
    balanced_repair_hist = Counter()
    for row in balanced_rows:
        balanced_family_stats[str(row["task_family_hint"])][str(row["outcome_label"])] += 1
        balanced_failure_hist[str(row["failure_mode_label"])] += 1
        balanced_repair_hist[str(row["repair_label"])] += 1
    write_json(run_dir / "family_stats.json", {key: dict(counter) for key, counter in balanced_family_stats.items()})
    write_json(run_dir / "failure_buckets.json", dict(balanced_failure_hist))
    write_json(run_dir / "repair_buckets.json", dict(balanced_repair_hist))
    write_json(run_dir / "raw_family_stats.json", {key: dict(counter) for key, counter in family_stats.items()})
    write_json(run_dir / "raw_failure_buckets.json", dict(failure_hist))
    write_json(run_dir / "raw_repair_buckets.json", dict(repair_hist))
    return FalsificationDatasetResult(run_dir=run_dir, candidates_path=candidates_path)
