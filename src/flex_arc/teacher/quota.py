from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import Any

from flex_arc.teacher.canonicalize import CanonicalTeacherCandidate


def _source_quota_map(records: list[CanonicalTeacherCandidate], config: dict[str, Any], budget: int) -> dict[str, int]:
    hypothesis_cfg = config.get("hypothesis", {})
    explicit = {str(key): int(value) for key, value in hypothesis_cfg.get("teacher_source_quotas", {}).items()}
    if explicit:
        return explicit
    sources = sorted({record.teacher_hypothesis.source for record in records})
    if not sources:
        return {}
    per_source = max(1, budget // len(sources))
    return {source: per_source for source in sources}


def _family_quota_map(config: dict[str, Any], budget: int) -> dict[str, int]:
    hypothesis_cfg = config.get("hypothesis", {})
    explicit = {str(key): int(value) for key, value in hypothesis_cfg.get("teacher_family_quotas", {}).items()}
    if explicit:
        return explicit
    weak_families = list(hypothesis_cfg.get("weak_families", []))
    if not weak_families:
        return {}
    per_family = max(1, budget // max(1, len(weak_families)))
    return {family: per_family for family in weak_families}


def rank_and_select_teacher_candidates(
    records: list[CanonicalTeacherCandidate],
    config: dict[str, Any],
    *,
    budget: int,
) -> tuple[list[CanonicalTeacherCandidate], dict[str, Any]]:
    hypothesis_cfg = config.get("hypothesis", {})
    threshold = float(hypothesis_cfg.get("teacher_novelty_threshold", 0.2))
    mode = str(hypothesis_cfg.get("teacher_novelty_filter_mode", "soft"))
    novelty_weight = float(hypothesis_cfg.get("teacher_novelty_weight", 2.5))
    confidence_weight = float(hypothesis_cfg.get("teacher_confidence_weight", 1.0))
    weak_bonus_weight = float(hypothesis_cfg.get("teacher_weak_family_bonus", 0.2))
    redundancy_penalty_weight = float(hypothesis_cfg.get("teacher_redundancy_penalty", 0.15))
    novelty_reserve = int(hypothesis_cfg.get("teacher_novelty_reserve", min(4, budget)))
    low_novelty_reserve = int(hypothesis_cfg.get("teacher_low_novelty_reserve", 2))
    weak_families = set(str(item) for item in hypothesis_cfg.get("weak_families", []))
    source_quotas = _source_quota_map(records, config, budget)
    family_quotas = _family_quota_map(config, budget)

    ranked = []
    for record in records:
        weak_bonus = weak_bonus_weight if record.canonical_family in weak_families else 0.0
        redundancy_penalty = redundancy_penalty_weight * max(0.0, float(record.collapse_size - 1))
        pre_score = (
            novelty_weight * float(record.novelty_score)
            + confidence_weight * float(record.candidate.proposal_score)
            + weak_bonus
            - redundancy_penalty
        )
        ranked.append(replace(record, redundancy_penalty=redundancy_penalty, pre_score=pre_score))

    ranked = sorted(
        ranked,
        key=lambda item: (
            float(item.pre_score),
            float(item.novelty_score),
            float(item.candidate.proposal_score),
        ),
        reverse=True,
    )

    selected: list[CanonicalTeacherCandidate] = []
    selected_ids: set[str] = set()
    source_counts: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()
    low_novelty_kept = 0

    novelty_first = [item for item in ranked if item.novelty_score >= threshold][: min(budget, novelty_reserve)]
    for item in novelty_first:
        selected.append(item)
        selected_ids.add(item.candidate.hypothesis_id)
        source_counts[item.teacher_hypothesis.source] += 1
        family_counts[item.canonical_family] += 1

    for item in ranked:
        if len(selected) >= budget or item.candidate.hypothesis_id in selected_ids:
            continue
        under_source_quota = source_counts[item.teacher_hypothesis.source] < source_quotas.get(item.teacher_hypothesis.source, budget)
        under_family_quota = family_counts[item.canonical_family] < family_quotas.get(item.canonical_family, budget)
        if not (under_source_quota and under_family_quota):
            continue
        if item.novelty_score < threshold and mode == "hard":
            if low_novelty_kept >= low_novelty_reserve:
                continue
            low_novelty_kept += 1
        selected.append(item)
        selected_ids.add(item.candidate.hypothesis_id)
        source_counts[item.teacher_hypothesis.source] += 1
        family_counts[item.canonical_family] += 1
        if len(selected) >= budget:
            break

    summary = {
        "budget": budget,
        "threshold": threshold,
        "filter_mode": mode,
        "selected_count": len(selected),
        "source_quotas": source_quotas,
        "family_quotas": family_quotas,
        "selected_by_source": dict(source_counts),
        "selected_by_family": dict(family_counts),
        "low_novelty_kept": low_novelty_kept,
        "novelty_reserve": novelty_reserve,
    }
    return selected, summary
