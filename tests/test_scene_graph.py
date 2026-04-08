from __future__ import annotations

from flex_arc.perception.handcrafted import HandcraftedObjectProposer
from flex_arc.scene_graph.builder import build_scene_graph


def test_scene_graph_has_nodes_and_networkx_conversion() -> None:
    world = HandcraftedObjectProposer().propose([[0, 1], [0, 1]])[0]
    graph = build_scene_graph(world)
    nx_graph = graph.to_networkx()
    assert "background" in nx_graph.nodes
    assert len(graph.nodes) == 2

