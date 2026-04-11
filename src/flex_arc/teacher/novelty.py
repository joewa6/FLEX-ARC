from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from typing import Any

from flex_arc.hypothesis.types import HypothesisCandidate
from flex_arc.teacher.canonicalize import CanonicalTeacherCandidate, canonical_shell_signatures


def _nearest_shell_signature(
    record: CanonicalTeacherCandidate,
    shell_rows: list[dict[str, Any]],
) -> tuple[str, str]:
    for row in shell_rows:
        if row["canonical_signature"] == record.canonical_signature:
            return str(row["canonical_signature"]), "exact_shell_duplicate"
    for row in shell_rows:
        if row["binding_signature"] == record.canonical_binding_signature:
            return str(row["canonical_signature"]), "binding_overlap"
    for row in shell_rows:
        if row["delta_signature"] == record.delta_signature:
            return str(row["canonical_signature"]), "delta_overlap"
    for row in shell_rows:
        if row["action_signature"] == record.action_signature:
            return str(row["canonical_signature"]), "action_overlap"
    return "", "teacher_only_novel"


def score_teacher_candidate_novelty(
    records: list[CanonicalTeacherCandidate],
    shell_candidates: list[HypothesisCandidate],
) -> tuple[list[CanonicalTeacherCandidate], dict[str, Any]]:
    shell_rows = canonical_shell_signatures(shell_candidates)
    shell_canonical = {row["canonical_signature"] for row in shell_rows}
    shell_binding = {row["binding_signature"] for row in shell_rows}
    shell_delta = {row["delta_signature"] for row in shell_rows}
    shell_action = {row["action_signature"] for row in shell_rows}
    shell_family = {row["family"] for row in shell_rows}

    scored: list[CanonicalTeacherCandidate] = []
    by_source: dict[str, list[float]] = defaultdict(list)
    reasons: Counter[str] = Counter()
    for record in records:
        graph_novel = 0.0 if record.canonical_signature in shell_canonical else 1.0
        binding_novel = 0.0 if record.canonical_binding_signature in shell_binding else 1.0
        delta_novel = 0.0 if record.delta_signature in shell_delta else 1.0
        action_novel = 0.0 if record.action_signature in shell_action else 1.0
        family_bonus = 0.1 if record.canonical_family not in shell_family else 0.0
        perspective_penalty = 0.15 if record.candidate.source_perspective != "identity" and graph_novel == 0.0 else 0.0
        novelty = max(
            0.0,
            min(
                1.0,
                0.40 * graph_novel
                + 0.20 * binding_novel
                + 0.25 * delta_novel
                + 0.15 * action_novel
                + family_bonus
                - perspective_penalty,
            ),
        )
        nearest, reason = _nearest_shell_signature(record, shell_rows)
        reasons[reason] += 1
        by_source[record.teacher_hypothesis.source].append(novelty)
        scored.append(
            replace(
                record,
                novelty_score=novelty,
                nearest_shell_signature=nearest,
                novelty_reason=reason,
            )
        )

    summary = {
        "shell_candidate_count": len(shell_candidates),
        "teacher_candidate_count": len(records),
        "non_shell_novel_candidates": sum(1 for item in scored if item.novelty_reason == "teacher_only_novel"),
        "novelty_reason_histogram": dict(reasons),
        "novelty_by_source": {
            key: {
                "count": len(values),
                "mean_novelty": sum(values) / max(1, len(values)),
                "max_novelty": max(values) if values else 0.0,
            }
            for key, values in by_source.items()
        },
    }
    return scored, summary
