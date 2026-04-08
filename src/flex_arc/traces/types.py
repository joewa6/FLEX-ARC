from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TraceNode:
    node_id: str
    operator: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TraceEdge:
    source: str
    target: str
    edge_type: str = "sequence"


@dataclass(frozen=True)
class TraceGraph:
    nodes: list[TraceNode]
    edges: list[TraceEdge] = field(default_factory=list)
    score: float = 0.0
    source_trace_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class TraceEmbedding:
    trace_id: str
    vector: list[float]

