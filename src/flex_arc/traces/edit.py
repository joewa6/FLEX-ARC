from __future__ import annotations

from flex_arc.traces.types import TraceGraph, TraceNode


def splice_traces(prefix: TraceGraph, suffix: TraceGraph, *, score: float | None = None) -> TraceGraph:
    nodes = prefix.nodes + [
        TraceNode(f"s{idx}_{node.node_id}", node.operator, dict(node.params))
        for idx, node in enumerate(suffix.nodes)
    ]
    return TraceGraph(nodes=nodes, score=score if score is not None else (prefix.score + suffix.score) / 2)


def patch_operator_params(trace: TraceGraph, node_id: str, params: dict) -> TraceGraph:
    nodes = [
        TraceNode(node.node_id, node.operator, {**node.params, **params}) if node.node_id == node_id else node
        for node in trace.nodes
    ]
    return TraceGraph(nodes=nodes, edges=trace.edges, score=trace.score, source_trace_ids=trace.source_trace_ids)

