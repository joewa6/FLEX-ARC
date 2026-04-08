from __future__ import annotations

from flex_arc.perception.handcrafted import HandcraftedObjectProposer
from flex_arc.perception.summary import summarize_worlds


def test_parse_summaries_include_multiple_world_stats() -> None:
    worlds = HandcraftedObjectProposer(max_candidate_parses=4).propose([[0, 1], [2, 0]])
    rows = summarize_worlds("task", worlds)
    assert len(rows) > 1
    assert {"parse_id", "object_count", "graph_nodes", "graph_edges"}.issubset(rows[0])

