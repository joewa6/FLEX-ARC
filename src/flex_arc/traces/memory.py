from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np

from flex_arc.traces.types import TraceEmbedding, TraceGraph, TraceNode
from flex_arc.utils.serialization import read_jsonl, write_jsonl


class TraceMemory:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.traces: dict[str, TraceGraph] = {}
        self.embeddings: dict[str, TraceEmbedding] = {}
        if self.path.exists():
            self.load()

    def add(self, trace_id: str, trace: TraceGraph, embedding: list[float]) -> None:
        self.traces[trace_id] = trace
        self.embeddings[trace_id] = TraceEmbedding(trace_id, embedding)

    def retrieve(self, query: list[float], top_k: int = 5) -> list[tuple[str, float]]:
        if not self.embeddings:
            return []
        q = np.array(query, dtype=float)
        scores = []
        for trace_id, emb in self.embeddings.items():
            v = np.array(emb.vector, dtype=float)
            denom = max(float(np.linalg.norm(q) * np.linalg.norm(v)), 1e-8)
            scores.append((trace_id, float(np.dot(q, v) / denom)))
        return sorted(scores, key=lambda x: x[1], reverse=True)[:top_k]

    def save(self) -> None:
        rows = []
        for trace_id, trace in self.traces.items():
            rows.append({"trace_id": trace_id, "trace": asdict(trace), "embedding": self.embeddings[trace_id].vector})
        write_jsonl(self.path, rows)

    def load(self) -> None:
        for row in read_jsonl(self.path):
            trace = row["trace"]
            self.add(
                row["trace_id"],
                TraceGraph(nodes=[TraceNode(**node) for node in trace["nodes"]], score=trace.get("score", 0.0)),
                row["embedding"],
            )

