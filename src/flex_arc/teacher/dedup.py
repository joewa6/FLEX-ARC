from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from typing import Any

from flex_arc.teacher.canonicalize import CanonicalTeacherCandidate


def _priority(record: CanonicalTeacherCandidate) -> tuple[float, int, int]:
    return (
        float(record.candidate.proposal_score),
        -int(record.candidate.composition_depth),
        int(record.candidate.source_perspective == "identity"),
    )


def _collapse_records(
    representative: CanonicalTeacherCandidate,
    duplicates: list[CanonicalTeacherCandidate],
    reason: str,
) -> CanonicalTeacherCandidate:
    collapsed_sources = tuple(sorted({item.teacher_hypothesis.source for item in duplicates}))
    collapsed_perspectives = tuple(sorted({item.candidate.source_perspective for item in duplicates}))
    return replace(
        representative,
        collapse_size=len(duplicates),
        collapsed_sources=collapsed_sources,
        collapsed_perspectives=collapsed_perspectives,
        dedup_reason=reason,
        redundancy_penalty=max(0.0, float(len(duplicates) - 1)),
    )


def dedup_teacher_candidates(
    records: list[CanonicalTeacherCandidate],
) -> tuple[list[CanonicalTeacherCandidate], dict[str, Any]]:
    hierarchy = [
        ("canonical_signature", lambda item: item.canonical_signature),
        (
            "operator_binding_shape",
            lambda item: repr(
                (
                    item.operator_signature,
                    item.canonical_binding_signature,
                    item.candidate.expected_output_shape_behavior,
                )
            ),
        ),
        ("delta_signature", lambda item: item.delta_signature),
        (
            "family_action_subset",
            lambda item: repr((item.canonical_family, item.action_signature, item.subset_signature)),
        ),
    ]
    remaining = sorted(records, key=_priority, reverse=True)
    selected: list[CanonicalTeacherCandidate] = []
    collapse_counter: Counter[str] = Counter()
    collapse_by_source: dict[str, Counter[str]] = defaultdict(Counter)
    collapse_by_family: dict[str, Counter[str]] = defaultdict(Counter)
    collapse_by_perspective: dict[str, Counter[str]] = defaultdict(Counter)

    while remaining:
        representative = remaining.pop(0)
        duplicates = [representative]
        dedup_reason = "kept_unique"
        for name, key_fn in hierarchy:
            key = key_fn(representative)
            same_key = [item for item in remaining if key_fn(item) == key]
            if same_key:
                duplicates.extend(same_key)
                remaining = [item for item in remaining if item not in same_key]
                dedup_reason = name
                break
        collapsed = _collapse_records(representative, duplicates, dedup_reason)
        selected.append(collapsed)
        if len(duplicates) > 1:
            collapse_counter[dedup_reason] += len(duplicates) - 1
            for item in duplicates:
                collapse_by_source[item.teacher_hypothesis.source][dedup_reason] += 1
                collapse_by_family[item.canonical_family][dedup_reason] += 1
                collapse_by_perspective[item.candidate.source_perspective][dedup_reason] += 1

    summary = {
        "raw_count": len(records),
        "deduped_count": len(selected),
        "collapse_ratio": 1.0 - (len(selected) / max(1, len(records))),
        "collapse_histogram": dict(collapse_counter),
        "collapse_by_source": {key: dict(value) for key, value in collapse_by_source.items()},
        "collapse_by_family": {key: dict(value) for key, value in collapse_by_family.items()},
        "collapse_by_perspective": {key: dict(value) for key, value in collapse_by_perspective.items()},
    }
    return selected, summary
