from __future__ import annotations

from flex_arc.operators.registry import default_operator_registry
from flex_arc.traces.types import TraceGraph

Grid = list[list[int]]


def execute_trace(grid: Grid, trace: TraceGraph, registry: dict | None = None) -> Grid:
    registry = registry or default_operator_registry()
    out = [row[:] for row in grid]
    for node in trace.nodes:
        operator = registry[node.operator]
        out = operator.execute(out, node.params)
    return out

