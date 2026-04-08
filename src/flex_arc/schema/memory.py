from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from flex_arc.schema.types import SchemaTemplate
from flex_arc.utils.serialization import read_jsonl, write_jsonl


class SchemaMemory:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.schemas: dict[str, SchemaTemplate] = {}
        if self.path.exists():
            self.load()

    def add(self, schema: SchemaTemplate) -> None:
        self.schemas[schema.schema_id] = schema

    def all(self) -> list[SchemaTemplate]:
        return list(self.schemas.values())

    def save(self) -> None:
        write_jsonl(self.path, [asdict(schema) for schema in self.schemas.values()])

    def load(self) -> None:
        for row in read_jsonl(self.path):
            self.add(SchemaTemplate(**row))

