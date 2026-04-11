from __future__ import annotations

from collections import Counter
from typing import Any

from flex_arc.teacher.canonicalize import CanonicalTeacherCandidate


def records_to_rows(records: list[CanonicalTeacherCandidate], *, stage: str) -> list[dict[str, Any]]:
    return [record.to_row(stage=stage) for record in records]


def summarize_teacher_candidate_sets(
    raw_records: list[CanonicalTeacherCandidate],
    deduped_records: list[CanonicalTeacherCandidate],
    ranked_records: list[CanonicalTeacherCandidate],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    source_mix = {
        "raw": dict(Counter(record.teacher_hypothesis.source for record in raw_records)),
        "deduped": dict(Counter(record.teacher_hypothesis.source for record in deduped_records)),
        "ranked": dict(Counter(record.teacher_hypothesis.source for record in ranked_records)),
    }
    family_mix = {
        "raw": dict(Counter(record.canonical_family for record in raw_records)),
        "deduped": dict(Counter(record.canonical_family for record in deduped_records)),
        "ranked": dict(Counter(record.canonical_family for record in ranked_records)),
    }
    novelty_summary = {
        "raw_candidates": len(raw_records),
        "deduped_candidates": len(deduped_records),
        "ranked_candidates": len(ranked_records),
        "non_shell_novel_ranked": sum(1 for record in ranked_records if record.novelty_reason == "teacher_only_novel"),
        "mean_ranked_novelty": sum(float(record.novelty_score) for record in ranked_records) / max(1, len(ranked_records)),
    }
    return novelty_summary, source_mix, family_mix
