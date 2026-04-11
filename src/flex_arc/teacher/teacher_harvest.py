"""
Teacher harvest pipeline.

Orchestrates the full teacher → normalize → falsify → label → emit flow.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flex_arc.data.loader import load_tasks
from flex_arc.hypothesis.binding_rule_inferer import infer_bindings_for_hypothesis
from flex_arc.hypothesis.compactness_ranker import score_hypothesis_evaluation
from flex_arc.hypothesis.falsification_engine import falsify_hypothesis
from flex_arc.hypothesis.hypothesis_proposer import propose_non_teacher_task_hypotheses
from flex_arc.hypothesis.hypothesis_repair import propose_repairs
from flex_arc.hypothesis.pair_delta_encoder import encode_task_deltas
from flex_arc.hypothesis.prior_features import (
    enrich_with_targets,
    make_hypothesis_feature_row,
)
from flex_arc.hypothesis.types import HypothesisCandidate
from flex_arc.teacher.teacher_normalize import dedup_candidates
from flex_arc.teacher.teacher_runtime import collect_teacher_candidate_pairs
from flex_arc.teacher.types import TeacherHarvestRow, TeacherHypothesis
from flex_arc.utils.logging import make_run_dir
from flex_arc.utils.serialization import write_json, write_jsonl


@dataclass(frozen=True)
class TeacherHarvestResult:
    run_dir: Path
    harvest_path: Path
    summary: dict[str, Any]


def _build_harvest_row(
    task: Any,
    deltas: list[Any],
    teacher_hyp: TeacherHypothesis | None,
    candidate: HypothesisCandidate,
    bindings: list[Any],
    evaluation: Any,
    best_repaired: Any,
    candidate_rank_before: int,
    candidate_rank_after: int,
    hypothesis_cfg: dict[str, Any],
) -> dict[str, Any]:
    """
    Build a harvest row with the full prior-training feature schema.

    Calls make_hypothesis_feature_row + enrich_with_targets so the row is
    directly usable by train_hypothesis_prior without any schema translation.
    """
    teacher_source = ""
    teacher_hyp_id = ""
    raw_payload: dict[str, Any] = {}
    teacher_confidence = candidate.proposal_score

    if teacher_hyp is not None:
        teacher_source = teacher_hyp.source
        teacher_hyp_id = teacher_hyp.teacher_hypothesis_id
        raw_payload = dict(teacher_hyp.raw_teacher_payload)
        teacher_confidence = teacher_hyp.confidence
    elif "teacher_source" in candidate.metadata:
        teacher_source = str(candidate.metadata.get("teacher_source", ""))
        teacher_hyp_id = str(candidate.metadata.get("teacher_hypothesis_id", ""))
        raw_payload = dict(candidate.metadata.get("raw_teacher_payload", {}))

    # Full feature row (same schema as falsification_dataset)
    base_row = make_hypothesis_feature_row(task, deltas, candidate, bindings)
    base_row["candidate_rank_before_falsification"] = float(candidate_rank_before)
    base_row["candidate_rank_after_falsification"] = float(candidate_rank_after)
    base_row["binding_consistency_score"] = float(evaluation.failure_summary.get("binding_consistency_score", 0.0))
    base_row["source_generator"] = candidate.source_generator
    base_row["source_perspective"] = candidate.source_perspective

    # Enrich with all target labels (outcome_label, failure_mode_label, repair_label, etc.)
    row = enrich_with_targets(base_row, evaluation, best_repaired)

    # Teacher-specific provenance fields (additive — don't clash with prior schema)
    row["teacher_source"] = teacher_source
    row["teacher_hypothesis_id"] = teacher_hyp_id
    row["normalized_hypothesis_id"] = candidate.hypothesis_id
    row["teacher_confidence"] = float(teacher_confidence)
    row["survived_exact"] = bool(evaluation.exact_consistency >= 1.0)
    row["survived_near"] = bool(evaluation.mean_pair_consistency >= 0.5)
    row["raw_teacher_payload"] = raw_payload

    return row


def run_teacher_harvest(config: dict[str, Any]) -> TeacherHarvestResult:
    """
    Full teacher harvest pipeline.

    For each task:
    1. Encode pair deltas
    2. Build canonical teacher request
    3. Query all enabled teachers
    4. Normalize outputs
    5. Merge with base shell hypotheses (optionally)
    6. Deduplicate
    7. Falsify through the shell
    8. Label outcomes
    9. Emit harvest rows
    """
    hypothesis_cfg = config.get("hypothesis", {})
    teacher_cfg = config.get("teacher", {})
    run_cfg = config.get("run", {})

    out_root = Path(hypothesis_cfg.get("teacher_harvest_output_dir", "outputs/teacher_harvest"))
    run_name = run_cfg.get("name", "plan6_teacher_harvest")
    run_dir = make_run_dir(out_root, run_name)

    # Load tasks
    data_cfg = config.get("data", {})
    tasks = load_tasks(
        data_cfg.get("dataset", "arc_agi_1"),
        data_cfg.get("eval_split", "train"),
        data_cfg.get("processed_root", "data/processed"),
        limit=data_cfg.get("debug_limit"),
    )

    include_synthetic = bool(teacher_cfg.get("include_synthetic_for_harvest", False))
    candidate_budget = int(hypothesis_cfg.get("teacher_candidate_budget", 128))
    top_k_per_source = int(hypothesis_cfg.get("teacher_top_k_per_source", 48))
    repair_budget = int(hypothesis_cfg.get("repair_budget", 3))
    repair_probe_count = int(hypothesis_cfg.get("repair_probe_count", 6))
    merge_base_proposals = bool(hypothesis_cfg.get("teacher_merge_base_proposals", True))

    all_harvest_rows: list[dict[str, Any]] = []
    all_raw_candidate_rows: list[dict[str, Any]] = []
    all_deduped_candidate_rows: list[dict[str, Any]] = []
    all_ranked_candidate_rows: list[dict[str, Any]] = []
    novelty_rows: list[dict[str, Any]] = []
    source_mix_rows: list[dict[str, Any]] = []
    family_mix_rows: list[dict[str, Any]] = []
    source_stats: dict[str, Counter[str]] = defaultdict(Counter)
    family_stats: dict[str, Counter[str]] = defaultdict(Counter)
    failure_hist: Counter[str] = Counter()

    for task in tasks:
        deltas = encode_task_deltas(
            task,
            max_candidate_parses=int(config.get("model", {}).get("max_candidate_parses", 4)),
        )
        base_hypotheses = propose_non_teacher_task_hypotheses(task, deltas, config)
        teacher_collection = collect_teacher_candidate_pairs(
            task,
            deltas,
            config,
            shell_candidates=base_hypotheses,
            include_synthetic=include_synthetic,
            candidate_budget=candidate_budget,
            top_k_per_source=top_k_per_source,
        )
        teacher_pairs: list[tuple[TeacherHypothesis | None, HypothesisCandidate]] = [
            (teacher_hyp, candidate) for teacher_hyp, candidate in teacher_collection.pairs
        ]
        for teacher_name, stats in teacher_collection.source_stats.items():
            source_stats[teacher_name].update(stats)
        all_raw_candidate_rows.extend(teacher_collection.raw_rows)
        all_deduped_candidate_rows.extend(teacher_collection.deduped_rows)
        all_ranked_candidate_rows.extend(teacher_collection.ranked_rows)
        if teacher_collection.novelty_summary:
            novelty_rows.append({"task_id": task.task_id, **teacher_collection.novelty_summary})
        if teacher_collection.source_mix:
            source_mix_rows.append({"task_id": task.task_id, **teacher_collection.source_mix})
        if teacher_collection.family_mix:
            family_mix_rows.append({"task_id": task.task_id, **teacher_collection.family_mix})

        # Optionally merge with base shell proposals
        if merge_base_proposals:
            for hyp in base_hypotheses:
                teacher_pairs.append((None, hyp))
        deduped = dedup_candidates(teacher_pairs)[:candidate_budget]

        # Falsify all candidates
        evaluations = []
        for rank, (teacher_hyp, candidate) in enumerate(deduped, start=1):
            try:
                bindings = infer_bindings_for_hypothesis(task, candidate)
                evaluation = falsify_hypothesis(task, candidate)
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
            except Exception:
                continue
            evaluations.append((teacher_hyp, candidate, bindings, evaluation, rank))

        # Sort by score for post-rank
        sorted_evals = sorted(evaluations, key=lambda x: (x[3].ranking_score, x[3].exact_consistency), reverse=True)
        post_rank_map = {item[1].hypothesis_id: idx for idx, item in enumerate(sorted_evals, start=1)}

        # Repair top candidates
        repair_candidates = sorted(evaluations, key=lambda x: x[3].mean_pair_consistency, reverse=True)[:repair_probe_count]
        repair_best: dict[str, Any] = {}
        for teacher_hyp, candidate, bindings, evaluation, _ in repair_candidates:
            try:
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
                    ) > (best_eval.exact_consistency, best_eval.mean_pair_consistency):
                        best_eval = repaired_eval
                if best_eval is not None:
                    repair_best[candidate.hypothesis_id] = best_eval
            except Exception:
                pass

        # Emit harvest rows
        for teacher_hyp, candidate, bindings, evaluation, rank_before in evaluations:
            rank_after = post_rank_map.get(candidate.hypothesis_id, rank_before)
            best_repaired = repair_best.get(candidate.hypothesis_id)
            row = _build_harvest_row(
                task=task,
                deltas=deltas,
                teacher_hyp=teacher_hyp,
                candidate=candidate,
                bindings=bindings,
                evaluation=evaluation,
                best_repaired=best_repaired,
                candidate_rank_before=rank_before,
                candidate_rank_after=rank_after,
                hypothesis_cfg=hypothesis_cfg,
            )
            all_harvest_rows.append(row)
            family_stats[row["template_family"]][row["outcome_label"]] += 1
            failure_hist[row["outcome_label"]] += 1

    # Write outputs
    harvest_path = run_dir / "harvest_rows.jsonl"
    write_jsonl(harvest_path, all_harvest_rows)
    write_jsonl(run_dir / "teacher_candidates_raw.jsonl", all_raw_candidate_rows)
    write_jsonl(run_dir / "teacher_candidates_deduped.jsonl", all_deduped_candidate_rows)
    write_jsonl(run_dir / "teacher_candidates_ranked.jsonl", all_ranked_candidate_rows)
    write_jsonl(run_dir / "novelty_summary.jsonl", novelty_rows)
    write_jsonl(run_dir / "source_mix.jsonl", source_mix_rows)
    write_jsonl(run_dir / "family_mix.jsonl", family_mix_rows)

    survived_exact = sum(1 for row in all_harvest_rows if row.get("survived_exact"))
    survived_near = sum(1 for row in all_harvest_rows if row.get("survived_near"))

    summary = {
        "total_rows": len(all_harvest_rows),
        "survived_exact": survived_exact,
        "survived_near": survived_near,
        "tasks": len(tasks),
        "teachers": sorted(source_stats.keys()),
        "source_stats": {k: dict(v) for k, v in source_stats.items()},
        "family_stats": {k: dict(v) for k, v in family_stats.items()},
        "failure_histogram": dict(failure_hist),
        "teacher_source_histogram": dict(
            Counter(str(row.get("teacher_source", "shell")) for row in all_harvest_rows)
        ),
        "source_exact_counts": {
            src: sum(1 for row in all_harvest_rows if row.get("teacher_source") == src and row.get("survived_exact"))
            for src in set(row.get("teacher_source", "shell") for row in all_harvest_rows)
        },
    }
    write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "family_stats.json", {k: dict(v) for k, v in family_stats.items()})
    write_json(run_dir / "failure_buckets.json", dict(failure_hist))
    write_json(
        run_dir / "novelty_summary.json",
        {
            "tasks": len(tasks),
            "non_shell_novel_ranked": sum(
                int(row.get("novelty_reason") == "teacher_only_novel")
                for row in all_ranked_candidate_rows
            ),
            "mean_ranked_novelty": (
                sum(float(row.get("novelty_score", 0.0)) for row in all_ranked_candidate_rows)
                / max(1, len(all_ranked_candidate_rows))
            ),
            "source_stats": {k: dict(v) for k, v in source_stats.items()},
        },
    )
    write_json(
        run_dir / "source_mix.json",
        {
            "raw": dict(Counter(row.get("teacher_source", "unknown") for row in all_raw_candidate_rows)),
            "ranked": dict(Counter(row.get("teacher_source", "unknown") for row in all_ranked_candidate_rows)),
        },
    )
    write_json(
        run_dir / "family_mix.json",
        {
            "raw": dict(Counter(row.get("template_family", "unknown") for row in all_raw_candidate_rows)),
            "ranked": dict(Counter(row.get("template_family", "unknown") for row in all_ranked_candidate_rows)),
        },
    )
    write_json(
        run_dir / "provenance_summary.json",
        {
            "source_histogram": dict(Counter(row.get("teacher_source", "shell") for row in all_harvest_rows)),
            "perspective_histogram": dict(Counter(row.get("source_perspective", "identity") for row in all_harvest_rows)),
        },
    )

    return TeacherHarvestResult(run_dir=run_dir, harvest_path=harvest_path, summary=summary)
