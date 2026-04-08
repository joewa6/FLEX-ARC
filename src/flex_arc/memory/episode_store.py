from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from flex_arc.traces.types import TraceEdge, TraceGraph, TraceNode
from flex_arc.utils.serialization import read_jsonl, write_jsonl


@dataclass(frozen=True)
class EpisodeRecord:
    task_id: str
    dataset: str
    split: str
    timestamp: str
    parse_id: str
    parse_signature: dict[str, Any]
    schema_id: str
    trace_id: str
    trace_graph: TraceGraph
    trace_fragments: list[str]
    score: float
    score_breakdown: dict[str, float]
    solved: bool
    train_consistency: float
    compactness: float
    dead_copy: bool
    fallback: bool
    failure_tag: str | None
    output_shape_mismatch: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "EpisodeRecord":
        trace = row["trace_graph"]
        return cls(
            task_id=row["task_id"],
            dataset=row["dataset"],
            split=row["split"],
            timestamp=row["timestamp"],
            parse_id=row["parse_id"],
            parse_signature=row.get("parse_signature", {}),
            schema_id=row["schema_id"],
            trace_id=row["trace_id"],
            trace_graph=TraceGraph(
                nodes=[TraceNode(**node) for node in trace.get("nodes", [])],
                edges=[TraceEdge(**edge) for edge in trace.get("edges", [])],
                score=trace.get("score", 0.0),
                source_trace_ids=trace.get("source_trace_ids", []),
            ),
            trace_fragments=list(row.get("trace_fragments", [])),
            score=float(row.get("score", 0.0)),
            score_breakdown={k: float(v) for k, v in row.get("score_breakdown", {}).items()},
            solved=bool(row.get("solved", False)),
            train_consistency=float(row.get("train_consistency", 0.0)),
            compactness=float(row.get("compactness", 0.0)),
            dead_copy=bool(row.get("dead_copy", False)),
            fallback=bool(row.get("fallback", False)),
            failure_tag=row.get("failure_tag"),
            output_shape_mismatch=bool(row.get("output_shape_mismatch", False)),
            metadata=row.get("metadata", {}),
        )


class EpisodeStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.records: list[EpisodeRecord] = []
        if self.path.exists():
            self.load()

    def add(self, record: EpisodeRecord) -> None:
        self.records.append(record)

    def all(self) -> list[EpisodeRecord]:
        return list(self.records)

    def best_by_task(self) -> dict[str, EpisodeRecord]:
        out: dict[str, EpisodeRecord] = {}
        for record in self.records:
            if record.task_id not in out or record.score > out[record.task_id].score:
                out[record.task_id] = record
        return out

    def remove_records(self, records: list[EpisodeRecord]) -> None:
        rejected = {(record.task_id, record.timestamp, record.trace_id) for record in records}
        self.records = [
            record
            for record in self.records
            if (record.task_id, record.timestamp, record.trace_id) not in rejected
        ]

    def save(self) -> None:
        write_jsonl(self.path, [record.to_dict() for record in self.records])

    def load(self) -> None:
        self.records = [EpisodeRecord.from_dict(row) for row in read_jsonl(self.path)]
