from __future__ import annotations

from pathlib import Path

from flex_arc.schema.memory import SchemaMemory
from flex_arc.traces.memory import TraceMemory


class ReasoningMemory:
    def __init__(self, root: str | Path) -> None:
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        self.schemas = SchemaMemory(root / "schemas.jsonl")
        self.traces = TraceMemory(root / "traces.jsonl")

    def save(self) -> None:
        self.schemas.save()
        self.traces.save()

