from __future__ import annotations

from dataclasses import dataclass

from flex_arc.consistency.types import CandidateExplanation, ConsistencyResult


@dataclass(frozen=True)
class SearchResult:
    explanation: CandidateExplanation | None
    consistency: ConsistencyResult | None
    steps: int
    stopped_reason: str
