from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SceneNode:
    node_id: str
    node_type: str
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SceneEdge:
    source: str
    target: str
    edge_type: str
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SceneGraph:
    nodes: list[SceneNode]
    edges: list[SceneEdge]
    graph_attrs: dict[str, Any] = field(default_factory=dict)

    def to_networkx(self):
        import networkx as nx

        graph = nx.MultiDiGraph(**self.graph_attrs)
        for node in self.nodes:
            graph.add_node(node.node_id, node_type=node.node_type, **node.attrs)
        for edge in self.edges:
            graph.add_edge(edge.source, edge.target, edge_type=edge.edge_type, **edge.attrs)
        return graph
