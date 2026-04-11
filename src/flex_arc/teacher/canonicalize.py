from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from flex_arc.hypothesis.delta_signature import candidate_delta_signature
from flex_arc.hypothesis.signature import (
    candidate_action_signature,
    candidate_binding_signature,
    candidate_subset_signature,
    trace_operator_multiset_signature,
    trace_operator_signature,
)
from flex_arc.hypothesis.types import HypothesisCandidate
from flex_arc.teacher.source_registry import teacher_source_kind
from flex_arc.teacher.types import TeacherHypothesis


@dataclass(frozen=True)
class CanonicalTeacherCandidate:
    teacher_hypothesis: TeacherHypothesis
    candidate: HypothesisCandidate
    source_kind: str
    canonical_signature: str
    canonical_family: str
    canonical_binding_signature: str
    operator_signature: str
    operator_multiset_signature: str
    delta_signature: str
    subset_signature: str
    action_signature: str
    novelty_score: float = 0.0
    nearest_shell_signature: str = ""
    novelty_reason: str = ""
    redundancy_penalty: float = 0.0
    pre_score: float = 0.0
    collapse_size: int = 1
    collapsed_sources: tuple[str, ...] = ()
    collapsed_perspectives: tuple[str, ...] = ()
    dedup_reason: str = ""

    def to_row(self, *, stage: str) -> dict[str, Any]:
        return {
            "stage": stage,
            "task_id": self.candidate.task_id,
            "teacher_source": self.teacher_hypothesis.source,
            "teacher_hypothesis_id": self.teacher_hypothesis.teacher_hypothesis_id,
            "source_kind": self.source_kind,
            "source_perspective": self.candidate.source_perspective,
            "source_generator": self.candidate.source_generator,
            "template_family": self.candidate.template_family or self.candidate.expected_family,
            "template_type": self.candidate.template_type,
            "binding_rule_type": self.candidate.binding_rule_type,
            "proposal_score": float(self.candidate.proposal_score),
            "canonical_signature": self.canonical_signature,
            "canonical_family": self.canonical_family,
            "canonical_binding_signature": self.canonical_binding_signature,
            "operator_signature": self.operator_signature,
            "operator_multiset_signature": self.operator_multiset_signature,
            "delta_signature": self.delta_signature,
            "subset_signature": self.subset_signature,
            "action_signature": self.action_signature,
            "novelty_score": float(self.novelty_score),
            "nearest_shell_signature": self.nearest_shell_signature,
            "novelty_reason": self.novelty_reason,
            "redundancy_penalty": float(self.redundancy_penalty),
            "teacher_pre_score": float(self.pre_score),
            "collapse_size": int(self.collapse_size),
            "collapsed_sources": list(self.collapsed_sources),
            "collapsed_perspectives": list(self.collapsed_perspectives),
            "dedup_reason": self.dedup_reason,
        }


def canonicalize_teacher_candidates(
    pairs: list[tuple[TeacherHypothesis, HypothesisCandidate]],
    config: dict[str, Any] | None = None,
) -> list[CanonicalTeacherCandidate]:
    records: list[CanonicalTeacherCandidate] = []
    for teacher_hyp, candidate in pairs:
        family = candidate.template_family or candidate.expected_family
        operator_signature = trace_operator_signature(candidate.operator_graph)
        operator_multiset_signature = trace_operator_multiset_signature(candidate.operator_graph)
        binding_signature = candidate_binding_signature(candidate)
        subset_signature = candidate_subset_signature(candidate)
        action_signature = candidate_action_signature(candidate)
        delta_signature = candidate_delta_signature(candidate)
        canonical_signature = repr(
            {
                "family": family,
                "operator_signature": operator_signature,
                "binding_signature": binding_signature,
                "shape_behavior": candidate.expected_output_shape_behavior,
                "composition_depth": int(candidate.composition_depth),
                "global_or_local": candidate.global_or_local,
                "uses_object_correspondence": bool(candidate.uses_object_correspondence),
                "uses_subset_selection": bool(candidate.uses_subset_selection),
                "uses_motif_extraction": bool(candidate.uses_motif_extraction),
            }
        )
        records.append(
            CanonicalTeacherCandidate(
                teacher_hypothesis=teacher_hyp,
                candidate=candidate,
                source_kind=teacher_source_kind(teacher_hyp.source, config),
                canonical_signature=canonical_signature,
                canonical_family=family,
                canonical_binding_signature=binding_signature,
                operator_signature=operator_signature,
                operator_multiset_signature=operator_multiset_signature,
                delta_signature=delta_signature,
                subset_signature=subset_signature,
                action_signature=action_signature,
            )
        )
    return records


def canonical_shell_signatures(candidates: list[HypothesisCandidate]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        rows.append(
            {
                "hypothesis_id": candidate.hypothesis_id,
                "canonical_signature": repr(
                    {
                        "family": candidate.template_family or candidate.expected_family,
                        "operator_signature": trace_operator_signature(candidate.operator_graph),
                        "binding_signature": candidate_binding_signature(candidate),
                        "shape_behavior": candidate.expected_output_shape_behavior,
                        "composition_depth": int(candidate.composition_depth),
                        "global_or_local": candidate.global_or_local,
                        "uses_object_correspondence": bool(candidate.uses_object_correspondence),
                        "uses_subset_selection": bool(candidate.uses_subset_selection),
                        "uses_motif_extraction": bool(candidate.uses_motif_extraction),
                    }
                ),
                "binding_signature": candidate_binding_signature(candidate),
                "delta_signature": candidate_delta_signature(candidate),
                "action_signature": candidate_action_signature(candidate),
                "family": candidate.template_family or candidate.expected_family,
                "source_perspective": candidate.source_perspective,
            }
        )
    return rows
