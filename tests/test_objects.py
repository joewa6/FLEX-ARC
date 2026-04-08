from __future__ import annotations

from flex_arc.perception.handcrafted import HandcraftedObjectProposer


def test_handcrafted_proposer_keeps_multiple_parses() -> None:
    worlds = HandcraftedObjectProposer(max_candidate_parses=4).propose([[0, 1, 1], [0, 0, 2], [3, 0, 2]])
    assert len(worlds) > 1
    assert worlds[0].parse_id == "components"
    assert len(worlds[0].objects) == 3

