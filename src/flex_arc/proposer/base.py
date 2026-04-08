from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from flex_arc.traces.types import TraceGraph


@dataclass(frozen=True)
class ProposedTrace:
    candidate_id: str
    parse_id: str
    schema_id: str
    trace_graph: TraceGraph
    source: str
    proposal_score: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ProgramProposer(Protocol):
    def propose(self, *, task, parse_summary: dict[str, Any], schema_hints: list[tuple[Any, float]]) -> list[ProposedTrace]:
        ...


def trace_operator_signature(trace: TraceGraph) -> str:
    return "->".join(node.operator for node in trace.nodes)
