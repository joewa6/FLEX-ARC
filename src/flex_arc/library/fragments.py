from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from flex_arc.traces.types import TraceGraph


@dataclass
class LibraryFragment:
    fragment_id: str
    trace_graph: TraceGraph
    operator_signature: str
    schemas: set[str] = field(default_factory=set)
    source_task_ids: set[str] = field(default_factory=set)
    usage_count: int = 0
    success_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def promoted(self) -> bool:
        return bool(self.metadata.get("promoted", False))

    def to_dict(self) -> dict[str, Any]:
        return {
            "fragment_id": self.fragment_id,
            "trace_graph": self.trace_graph,
            "operator_signature": self.operator_signature,
            "schemas": sorted(self.schemas),
            "source_task_ids": sorted(self.source_task_ids),
            "usage_count": self.usage_count,
            "success_count": self.success_count,
            "metadata": self.metadata,
        }
