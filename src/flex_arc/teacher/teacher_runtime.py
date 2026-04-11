from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from flex_arc.data.types import ArcTask
from flex_arc.hypothesis.types import HypothesisCandidate, PairDeltaRecord
from flex_arc.teacher.canonicalize import canonicalize_teacher_candidates
from flex_arc.teacher.dedup import dedup_teacher_candidates
from flex_arc.teacher.novelty import score_teacher_candidate_novelty
from flex_arc.teacher.quota import rank_and_select_teacher_candidates
from flex_arc.teacher.registry import build_teacher_stack, build_teacher_stack_including_synthetic
from flex_arc.teacher.teacher_metrics import records_to_rows, summarize_teacher_candidate_sets
from flex_arc.teacher.teacher_normalize import normalize_teacher_hypotheses
from flex_arc.teacher.teacher_serialize import build_teacher_request
from flex_arc.teacher.types import TeacherHypothesis


@dataclass(frozen=True)
class TeacherCandidateCollection:
    pairs: list[tuple[TeacherHypothesis, HypothesisCandidate]]
    source_stats: dict[str, dict[str, int]]
    teacher_names: list[str]
    raw_rows: list[dict[str, Any]] = field(default_factory=list)
    deduped_rows: list[dict[str, Any]] = field(default_factory=list)
    ranked_rows: list[dict[str, Any]] = field(default_factory=list)
    novelty_summary: dict[str, Any] = field(default_factory=dict)
    source_mix: dict[str, Any] = field(default_factory=dict)
    family_mix: dict[str, Any] = field(default_factory=dict)


def collect_teacher_candidate_pairs(
    task: ArcTask,
    deltas: list[PairDeltaRecord],
    config: dict[str, Any],
    *,
    shell_candidates: list[HypothesisCandidate] | None = None,
    include_synthetic: bool | None = None,
    candidate_budget: int | None = None,
    top_k_per_source: int | None = None,
    respect_teacher_enabled: bool = False,
) -> TeacherCandidateCollection:
    hypothesis_cfg = config.get("hypothesis", {})
    teacher_cfg = config.get("teacher", {})
    if respect_teacher_enabled and not bool(hypothesis_cfg.get("teacher_enabled", False)):
        return TeacherCandidateCollection(pairs=[], source_stats={}, teacher_names=[])

    include_synthetic_sources = (
        bool(teacher_cfg.get("include_synthetic_for_harvest", False))
        if include_synthetic is None
        else include_synthetic
    )
    teachers = (
        build_teacher_stack_including_synthetic(config)
        if include_synthetic_sources
        else build_teacher_stack(config)
    )
    if not teachers:
        return TeacherCandidateCollection(pairs=[], source_stats={}, teacher_names=[])

    budget = int(candidate_budget or hypothesis_cfg.get("teacher_candidate_budget", 128))
    per_source_limit = int(top_k_per_source or hypothesis_cfg.get("teacher_top_k_per_source", 48))
    request = build_teacher_request(task, deltas, config, candidate_budget=budget)
    shell_hypotheses = shell_candidates or []

    source_stats: dict[str, Counter[str]] = {}
    raw_pairs: list[tuple[TeacherHypothesis, HypothesisCandidate]] = []
    for teacher in teachers:
        teacher_name = teacher.name()
        source_counter = source_stats.setdefault(teacher_name, Counter())
        try:
            teacher_hyps = teacher.generate(request)[:per_source_limit]
        except Exception:
            source_counter["errors"] += 1
            continue
        normalized = normalize_teacher_hypotheses(task, teacher_hyps)
        for teacher_hyp, candidate in normalized:
            if candidate is None:
                source_counter["rejected"] += 1
                continue
            raw_pairs.append((teacher_hyp, candidate))
            source_counter["generated"] += 1

    if not raw_pairs:
        return TeacherCandidateCollection(
            pairs=[],
            source_stats={name: dict(counter) for name, counter in source_stats.items()},
            teacher_names=[teacher.name() for teacher in teachers],
        )

    canonical_records = canonicalize_teacher_candidates(raw_pairs, config)
    if bool(hypothesis_cfg.get("teacher_dedup_enabled", True)):
        deduped_records, dedup_summary = dedup_teacher_candidates(canonical_records)
    else:
        deduped_records = canonical_records
        dedup_summary = {
            "raw_count": len(canonical_records),
            "deduped_count": len(canonical_records),
            "collapse_ratio": 0.0,
            "collapse_histogram": {},
            "collapse_by_source": {},
            "collapse_by_family": {},
            "collapse_by_perspective": {},
        }
    novelty_records, novelty_summary = score_teacher_candidate_novelty(deduped_records, shell_hypotheses)
    ranked_records, quota_summary = rank_and_select_teacher_candidates(novelty_records, config, budget=budget)
    novelty_rollup, source_mix, family_mix = summarize_teacher_candidate_sets(
        canonical_records,
        deduped_records,
        ranked_records,
    )
    return TeacherCandidateCollection(
        pairs=[(record.teacher_hypothesis, record.candidate) for record in ranked_records[:budget]],
        source_stats={name: dict(counter) for name, counter in source_stats.items()},
        teacher_names=[teacher.name() for teacher in teachers],
        raw_rows=records_to_rows(canonical_records, stage="raw"),
        deduped_rows=records_to_rows(deduped_records, stage="deduped"),
        ranked_rows=records_to_rows(ranked_records[:budget], stage="ranked"),
        novelty_summary={
            **novelty_rollup,
            "dedup": dedup_summary,
            "novelty": novelty_summary,
            "quota": quota_summary,
        },
        source_mix=source_mix,
        family_mix=family_mix,
    )


def generate_teacher_candidates(
    task: ArcTask,
    deltas: list[PairDeltaRecord],
    config: dict[str, Any],
    *,
    shell_candidates: list[HypothesisCandidate] | None = None,
    include_synthetic: bool | None = None,
    candidate_budget: int | None = None,
    top_k_per_source: int | None = None,
) -> list[HypothesisCandidate]:
    collection = collect_teacher_candidate_pairs(
        task,
        deltas,
        config,
        shell_candidates=shell_candidates,
        include_synthetic=include_synthetic,
        candidate_budget=candidate_budget,
        top_k_per_source=top_k_per_source,
        respect_teacher_enabled=True,
    )
    return [candidate for _, candidate in collection.pairs]
