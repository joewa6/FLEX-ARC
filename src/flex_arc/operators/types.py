from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

Grid = list[list[int]]


@dataclass(frozen=True)
class OperatorSpec:
    name: str
    input_types: list[str]
    output_type: str
    param_schema: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Operator:
    spec: OperatorSpec
    fn: Callable[[Grid, dict[str, Any]], Grid]

    def execute(self, grid: Grid, params: dict[str, Any] | None = None) -> Grid:
        return self.fn(grid, params or {})

