from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SchemaTemplate:
    schema_id: str
    embedding: list[float]
    invariants: list[str] = field(default_factory=list)
    operator_motifs: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

