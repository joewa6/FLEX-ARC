from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from flex_arc.memory.episode_store import EpisodeRecord
from flex_arc.traces.types import TraceEdge, TraceGraph, TraceNode
from flex_arc.utils.serialization import read_jsonl, write_jsonl


@dataclass
class TraceFragmentRecord:
    fragment_id: str
    fragment_graph: TraceGraph
    operator_sequence_signature: str
    required_object_conditions: dict[str, Any]
    linked_schemas: list[str] = field(default_factory=list)
    usage_count: int = 0
    success_count: int = 0
    consistency_delta_sum: float = 0.0
    compactness_contribution_sum: float = 0.0
    last_seen: str | None = None

    @property
    def average_consistency_delta(self) -> float:
        return self.consistency_delta_sum / max(1, self.usage_count)

    @property
    def average_compactness_contribution(self) -> float:
        return self.compactness_contribution_sum / max(1, self.usage_count)

    def update(self, record: EpisodeRecord, *, baseline_consistency: float = 0.0) -> None:
        self.usage_count += 1
        self.success_count += int(record.solved)
        self.consistency_delta_sum += record.train_consistency - baseline_consistency
        self.compactness_contribution_sum += 1.0 / max(1.0, record.compactness)
        self.last_seen = record.timestamp
        if record.schema_id not in self.linked_schemas:
            self.linked_schemas.append(record.schema_id)

    def to_dict(self) -> dict:
        data = asdict(self)
        data.update(
            {
                "average_consistency_delta": self.average_consistency_delta,
                "average_compactness_contribution": self.average_compactness_contribution,
            }
        )
        return data

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "TraceFragmentRecord":
        graph = row["fragment_graph"]
        return cls(
            fragment_id=row["fragment_id"],
            fragment_graph=TraceGraph(
                nodes=[TraceNode(**node) for node in graph.get("nodes", [])],
                edges=[TraceEdge(**edge) for edge in graph.get("edges", [])],
                score=graph.get("score", 0.0),
                source_trace_ids=graph.get("source_trace_ids", []),
            ),
            operator_sequence_signature=row["operator_sequence_signature"],
            required_object_conditions=row.get("required_object_conditions", {}),
            linked_schemas=list(row.get("linked_schemas", [])),
            usage_count=int(row.get("usage_count", 0)),
            success_count=int(row.get("success_count", 0)),
            consistency_delta_sum=float(row.get("consistency_delta_sum", 0.0)),
            compactness_contribution_sum=float(row.get("compactness_contribution_sum", 0.0)),
            last_seen=row.get("last_seen"),
        )


def fragment_id_for_record(record: EpisodeRecord) -> str:
    ops = "_".join(node.operator for node in record.trace_graph.nodes)
    return f"{record.schema_id}:{ops}"


def make_fragment_record(record: EpisodeRecord) -> TraceFragmentRecord:
    ops = tuple(node.operator for node in record.trace_graph.nodes)
    return TraceFragmentRecord(
        fragment_id=fragment_id_for_record(record),
        fragment_graph=record.trace_graph,
        operator_sequence_signature="->".join(ops),
        required_object_conditions={
            "parse_source": record.parse_signature.get("source"),
            "object_count": record.parse_signature.get("object_count"),
        },
        linked_schemas=[record.schema_id],
    )


class TraceFragmentStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.fragments: dict[str, TraceFragmentRecord] = {}
        if self.path.exists():
            self.load()

    def update(self, record: EpisodeRecord, *, baseline_consistency: float = 0.0) -> TraceFragmentRecord:
        fragment_id = fragment_id_for_record(record)
        fragment = self.fragments.setdefault(fragment_id, make_fragment_record(record))
        fragment.update(record, baseline_consistency=baseline_consistency)
        return fragment

    def promoted(self, *, min_usage: int = 2, min_success: int = 1) -> list[TraceFragmentRecord]:
        return [
            fragment
            for fragment in self.fragments.values()
            if fragment.usage_count >= min_usage and fragment.success_count >= min_success
        ]

    def all(self) -> list[TraceFragmentRecord]:
        return list(self.fragments.values())

    def rebuild(self, records: list[EpisodeRecord]) -> None:
        self.fragments = {}
        for record in records:
            self.update(record)

    def save(self) -> None:
        write_jsonl(self.path, [fragment.to_dict() for fragment in self.fragments.values()])

    def load(self) -> None:
        self.fragments = {row["fragment_id"]: TraceFragmentRecord.from_dict(row) for row in read_jsonl(self.path)}
