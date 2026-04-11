from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from flex_arc.data.types import Grid


@dataclass(frozen=True)
class SerializedTaskView:
    task_id: str
    train_pairs: list[dict[str, Any]]
    test_inputs: list[Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TeacherRequest:
    task_id: str
    dataset: str
    split: str
    train_pairs: list[dict[str, Any]]
    test_inputs: list[Any]
    pair_delta_rows: list[dict[str, Any]]
    object_summary: dict[str, Any]
    task_family_hint: str
    weak_family_hint: str | None
    output_shape_behavior_hint: str
    perspective_variants: list[dict[str, Any]]
    candidate_budget: int
    allow_repairs: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TeacherHypothesis:
    """Normalized hypothesis produced by a teacher adapter."""

    source: str
    source_perspective: str
    teacher_hypothesis_id: str
    template_family: str
    template_type: str
    operator_graph: dict[str, Any]
    binding_rule_type: str
    binding_params: dict[str, Any]
    composition_depth: int
    global_or_local: str
    expected_output_shape_behavior: str
    uses_object_correspondence: bool
    uses_subset_selection: bool
    uses_motif_extraction: bool
    confidence: float
    notes: str
    raw_teacher_payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TeacherRepairSuggestion:
    teacher_hypothesis_id: str
    repair_type: str
    description: str
    suggested_params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TeacherHarvestRow:
    task_id: str
    dataset: str
    split: str
    teacher_source: str
    source_perspective: str
    teacher_hypothesis_id: str
    normalized_hypothesis_id: str
    template_family: str
    template_type: str
    binding_rule_type: str
    binding_params: dict[str, Any]
    proposal_score: float
    teacher_confidence: float
    exact_consistency: float
    mean_pair_consistency: float
    compactness: float
    sharedness: float
    dominant_failure: str
    failure_histogram: dict[str, Any]
    repair_label: str
    repair_score_delta: float
    ranking_score_before_repair: float
    ranking_score_after_repair: float
    candidate_rank_before_falsification: int
    candidate_rank_after_falsification: int
    survived_exact: bool
    survived_near: bool
    raw_teacher_payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TeacherDistillRow:
    task_id: str
    dataset: str
    split: str
    teacher_source: str
    source_perspective: str
    teacher_hypothesis_id: str
    normalized_hypothesis_id: str
    template_family: str
    template_type: str
    binding_rule_type: str
    survival_probability: float
    exactness_probability: float
    failure_mode: str
    repair_worthiness: float
    compactness: float
    sharedness: float
    is_imitation_target: bool
    imitation_quality: str
    raw_teacher_payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
