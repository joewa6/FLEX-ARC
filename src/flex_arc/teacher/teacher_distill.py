"""
Teacher distillation pipeline.

Converts raw harvest rows into:
1. prior_rows.jsonl — for training the prior model on survival/exactness/failure/repair
2. imitation_rows.jsonl — for training an internal proposer to imitate teacher survivors
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flex_arc.utils.logging import make_run_dir
from flex_arc.utils.serialization import read_jsonl, write_json, write_jsonl

# Thresholds for imitation row selection
_IMITATION_NEAR_THRESHOLD = 0.7
_IMITATION_REPAIR_THRESHOLD = 0.5


@dataclass(frozen=True)
class TeacherDistillResult:
    run_dir: Path
    prior_path: Path
    imitation_path: Path
    summary: dict[str, Any]


def _classify_imitation_quality(row: dict[str, Any]) -> str:
    """Classify the imitation quality of a harvest row."""
    if row.get("survived_exact"):
        return "exact"
    if row.get("survived_near") and float(row.get("mean_pair_consistency", 0.0)) >= _IMITATION_NEAR_THRESHOLD:
        return "near_high"
    if row.get("repair_label") == "repair_helped" and float(row.get("ranking_score_after_repair", 0.0)) > float(row.get("ranking_score_before_repair", 0.0)) + _IMITATION_REPAIR_THRESHOLD:
        return "repair_survivor"
    if row.get("survived_near"):
        return "near_low"
    return "junk"


def _estimate_survival_probability(rows: list[dict[str, Any]]) -> dict[str, float]:
    """
    Estimate per-family survival probability from a set of rows.
    Returns a dict mapping template_family -> survival_probability.
    """
    family_counts: dict[str, int] = Counter()
    family_exact: dict[str, int] = Counter()
    family_near: dict[str, int] = Counter()
    for row in rows:
        family = str(row.get("template_family", "unknown"))
        family_counts[family] += 1
        if row.get("survived_exact"):
            family_exact[family] += 1
        elif row.get("survived_near"):
            family_near[family] += 1
    result = {}
    for family, count in family_counts.items():
        exact = family_exact.get(family, 0)
        near = family_near.get(family, 0)
        result[family] = (exact + 0.5 * near) / max(1, count)
    return result


def _build_prior_row(row: dict[str, Any], family_survival: dict[str, float]) -> dict[str, Any]:
    """Build a prior training row from a harvest row."""
    family = str(row.get("template_family", "unknown"))
    survival_prob = family_survival.get(family, 0.0)
    exactness_prob = float(row.get("exact_consistency", 0.0))
    near_prob = float(row.get("mean_pair_consistency", 0.0))
    repair_label = str(row.get("repair_label", "repair_not_attempted"))
    repair_worthiness = 1.0 if repair_label == "repair_helped" else 0.0

    return {
        # Task identity
        "task_id": row.get("task_id", ""),
        "dataset": row.get("dataset", ""),
        "split": row.get("split", ""),
        # Teacher provenance
        "teacher_source": row.get("teacher_source", "shell"),
        "source_perspective": row.get("source_perspective", "identity"),
        # Hypothesis identity
        "normalized_hypothesis_id": row.get("normalized_hypothesis_id", ""),
        "template_family": family,
        "template_type": row.get("template_type", "unknown"),
        "binding_rule_type": row.get("binding_rule_type", "static_params"),
        # Prior prediction targets
        "survival_probability": survival_prob,
        "exactness_probability": exactness_prob,
        "near_probability": near_prob,
        "failure_mode": str(row.get("dominant_failure", "unknown")),
        "repair_worthiness": repair_worthiness,
        "compactness": float(row.get("compactness", 0.0)),
        "sharedness": float(row.get("sharedness", 0.0)),
        # Meta
        "outcome_label": row.get("outcome_label", "junk_hypothesis"),
        "repair_label": repair_label,
        "ranking_score_before_repair": float(row.get("ranking_score_before_repair", 0.0)),
        "ranking_score_after_repair": float(row.get("ranking_score_after_repair", 0.0)),
        "teacher_confidence": float(row.get("teacher_confidence", 0.0)),
        "proposal_score": float(row.get("proposal_score", 0.0)),
        "candidate_rank_before_falsification": int(row.get("candidate_rank_before_falsification", 0)),
        "failure_histogram": dict(row.get("failure_histogram", {})),
        "source_generator": row.get("source_generator", "unknown"),
    }


def _build_imitation_row(row: dict[str, Any], quality: str) -> dict[str, Any]:
    """Build an imitation training row from a harvest row."""
    return {
        # Task identity
        "task_id": row.get("task_id", ""),
        "dataset": row.get("dataset", ""),
        "split": row.get("split", ""),
        # Teacher provenance
        "teacher_source": row.get("teacher_source", "shell"),
        "source_perspective": row.get("source_perspective", "identity"),
        "teacher_hypothesis_id": row.get("teacher_hypothesis_id", ""),
        "normalized_hypothesis_id": row.get("normalized_hypothesis_id", ""),
        # What to imitate
        "template_family": row.get("template_family", "unknown"),
        "template_type": row.get("template_type", "unknown"),
        "binding_rule_type": row.get("binding_rule_type", "static_params"),
        "binding_params": dict(row.get("binding_params", {})),
        "imitation_quality": quality,
        # Outcome for weighting
        "exact_consistency": float(row.get("exact_consistency", 0.0)),
        "mean_pair_consistency": float(row.get("mean_pair_consistency", 0.0)),
        "ranking_score_before_repair": float(row.get("ranking_score_before_repair", 0.0)),
        "ranking_score_after_repair": float(row.get("ranking_score_after_repair", 0.0)),
        "teacher_confidence": float(row.get("teacher_confidence", 0.0)),
        "raw_teacher_payload": dict(row.get("raw_teacher_payload", {})),
    }


def run_teacher_distill(
    harvest_path: Path,
    config: dict[str, Any],
    run_dir: Path | None = None,
) -> TeacherDistillResult:
    """
    Build prior and imitation datasets from a teacher harvest.

    Args:
        harvest_path: Path to harvest_rows.jsonl (or directory containing it).
        config: Full config dict.
        run_dir: Output directory. If None, creates one under teacher_distill/.
    """
    if harvest_path.is_dir():
        harvest_path = harvest_path / "harvest_rows.jsonl"

    rows = read_jsonl(harvest_path)

    hypothesis_cfg = config.get("hypothesis", {})
    run_cfg = config.get("run", {})

    if run_dir is None:
        out_root = Path(hypothesis_cfg.get("teacher_distill_output_dir", "outputs/teacher_distill"))
        run_name = run_cfg.get("name", "plan6_teacher_distill")
        run_dir = make_run_dir(out_root, run_name)
    else:
        run_dir.mkdir(parents=True, exist_ok=True)

    # Estimate survival probabilities by family
    family_survival = _estimate_survival_probability(rows)

    # Build prior rows (all rows)
    prior_rows = [_build_prior_row(row, family_survival) for row in rows]

    # Build imitation rows (survivors and near-survivors only)
    imitation_rows = []
    for row in rows:
        quality = _classify_imitation_quality(row)
        if quality in ("exact", "near_high", "repair_survivor"):
            imitation_rows.append(_build_imitation_row(row, quality))

    # Write outputs
    prior_path = run_dir / "prior_rows.jsonl"
    imitation_path = run_dir / "imitation_rows.jsonl"
    write_jsonl(prior_path, prior_rows)
    write_jsonl(imitation_path, imitation_rows)

    # Build effectiveness summary
    source_effectiveness: dict[str, dict[str, Any]] = {}
    for source in set(str(r.get("teacher_source", "shell")) for r in rows):
        source_rows = [r for r in rows if r.get("teacher_source") == source]
        exact = sum(1 for r in source_rows if r.get("survived_exact"))
        near = sum(1 for r in source_rows if r.get("survived_near"))
        total = len(source_rows)
        source_effectiveness[source] = {
            "total": total,
            "exact": exact,
            "near": near,
            "exact_rate": exact / max(1, total),
            "near_rate": near / max(1, total),
        }

    family_breakdown: dict[str, dict[str, int]] = {}
    for row in rows:
        family = str(row.get("template_family", "unknown"))
        outcome = str(row.get("outcome_label", "unknown"))
        family_breakdown.setdefault(family, Counter())[outcome] = family_breakdown.get(family, Counter()).get(outcome, 0) + 1

    summary: dict[str, Any] = {
        "total_harvest_rows": len(rows),
        "prior_rows": len(prior_rows),
        "imitation_rows": len(imitation_rows),
        "survived_exact": sum(1 for r in rows if r.get("survived_exact")),
        "survived_near": sum(1 for r in rows if r.get("survived_near")),
        "source_effectiveness": source_effectiveness,
        "family_survival_estimates": family_survival,
        "family_breakdown": {k: dict(v) for k, v in family_breakdown.items()},
        "imitation_quality_histogram": dict(
            Counter(_classify_imitation_quality(r) for r in rows)
        ),
    }

    write_json(run_dir / "distill_summary.json", summary)

    return TeacherDistillResult(
        run_dir=run_dir,
        prior_path=prior_path,
        imitation_path=imitation_path,
        summary=summary,
    )


def run_teacher_distill_from_config(config: dict[str, Any]) -> TeacherDistillResult:
    """
    Run teacher distillation using config to find the harvest path.
    """
    hypothesis_cfg = config.get("hypothesis", {})
    harvest_path_str = hypothesis_cfg.get(
        "teacher_harvest_path",
        "outputs/teacher_harvest/plan6_teacher_harvest/harvest_rows.jsonl",
    )
    return run_teacher_distill(Path(harvest_path_str), config)
