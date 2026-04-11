from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from flex_arc.data.types import Grid
from flex_arc.traces.types import TraceGraph


@dataclass(frozen=True)
class PairDeltaRecord:
    task_id: str
    pair_index: int
    input_shape: tuple[int, int]
    output_shape: tuple[int, int]
    shape_delta: tuple[int, int]
    same_shape: bool
    input_background: int
    output_background: int
    input_colors: list[int]
    output_colors: list[int]
    added_colors: list[int]
    removed_colors: list[int]
    changed_fraction: float
    input_component_count: int
    output_component_count: int
    input_non_background_bbox: list[int] | None
    output_non_background_bbox: list[int] | None
    translation_hint: dict[str, int] | None = None
    tile_hint: dict[str, int] | None = None
    crop_hint: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BindingInference:
    pair_index: int
    rule_type: str
    success: bool
    params: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HypothesisCandidate:
    hypothesis_id: str
    task_id: str
    template_type: str
    binding_rule_type: str
    operator_graph: TraceGraph
    trace_id: str
    expected_family: str
    proposal_score: float
    template_family: str = ""
    binding_params: dict[str, Any] = field(default_factory=dict)
    composition_depth: int = 0
    global_or_local: str = "global"
    expected_output_shape_behavior: str = "unknown"
    uses_object_correspondence: bool = False
    uses_subset_selection: bool = False
    uses_motif_extraction: bool = False
    source_generator: str = "symbolic_proposer"
    source_perspective: str = "identity"
    source_fragments: list[str] = field(default_factory=list)
    supporting_evidence: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PairwiseFalsification:
    pair_index: int
    exact: bool
    consistency: float
    predicted: Grid
    target: Grid | None
    failure_type: str | None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RepairRecord:
    repair_type: str
    description: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HypothesisEvaluation:
    hypothesis: HypothesisCandidate
    bindings: list[BindingInference]
    pair_results: list[PairwiseFalsification]
    exact_consistency: float
    mean_pair_consistency: float
    falsification_score: float
    compactness: float
    cross_example_sharedness_score: float
    failure_summary: dict[str, Any]
    repair_history: list[RepairRecord] = field(default_factory=list)
    ranking_score: float = 0.0
    test_predictions: list[Grid] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis": self.hypothesis.to_dict(),
            "bindings": [item.to_dict() for item in self.bindings],
            "pair_results": [item.to_dict() for item in self.pair_results],
            "exact_consistency": self.exact_consistency,
            "mean_pair_consistency": self.mean_pair_consistency,
            "falsification_score": self.falsification_score,
            "compactness": self.compactness,
            "cross_example_sharedness_score": self.cross_example_sharedness_score,
            "failure_summary": self.failure_summary,
            "repair_history": [item.to_dict() for item in self.repair_history],
            "ranking_score": self.ranking_score,
            "test_predictions": self.test_predictions,
        }
