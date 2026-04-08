from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from flex_arc.data.types import Grid
from flex_arc.traces.types import TraceGraph


@dataclass(frozen=True)
class CandidateExplanation:
    candidate_id: str
    task_id: str
    parse_id: str
    schema_id: str
    trace_id: str
    trace: TraceGraph
    train_predictions: list[Grid] = field(default_factory=list)
    test_predictions: list[Grid] = field(default_factory=list)
    consistency: "ConsistencyResult | None" = None
    compactness: float = 0.0
    failure_reason: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["consistency"] = self.consistency.to_dict() if self.consistency else None
        return data


@dataclass(frozen=True)
class ConsistencyResult:
    exact_train_consistency: float
    compactness: float
    robustness: float
    failures: list[dict[str, Any]]
    ranking_score: float
    failure_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
