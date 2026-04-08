from __future__ import annotations

from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.proposer.dsl_program_proposer import DSLProgramProposer
from flex_arc.proposer.verification import verify_candidate
from flex_arc.schema.library import rank_schema_candidates


def _propose(task: ArcTask):
    parse_summary = {"parse_id": "p0", "object_count": 2}
    return DSLProgramProposer(max_candidates_per_schema=12, max_total_candidates=80).propose(
        task=task,
        parse_summary=parse_summary,
        schema_hints=rank_schema_candidates(task, parse_summary, top_k=8),
    )


def test_plan4_proposes_whole_grid_tile() -> None:
    task = ArcTask(
        "tile_whole",
        "unit",
        "train",
        [ArcPair([[1, 0]], [[1, 0, 1, 0]])],
        [ArcPair([[2, 0]], [[2, 0, 2, 0]])],
    )
    candidates = _propose(task)
    tile = [candidate for candidate in candidates if candidate.trace_graph.nodes[0].operator == "tile_pattern"]
    assert tile
    assert any(verify_candidate(task, candidate).exact_train_consistency == 1.0 for candidate in tile)


def test_plan4_proposes_constant_resize_fill() -> None:
    task = ArcTask(
        "fill",
        "unit",
        "train",
        [ArcPair([[1, 2], [3, 4]], [[9, 9, 9], [9, 9, 9]])],
        [ArcPair([[0]], [[9, 9, 9], [9, 9, 9]])],
    )
    candidates = _propose(task)
    fills = [candidate for candidate in candidates if candidate.trace_graph.nodes[0].operator == "resize_fill"]
    assert fills
    assert any(verify_candidate(task, candidate).exact_train_consistency == 1.0 for candidate in fills)


def test_plan4_non_integer_tile_does_not_emit_tile_candidate() -> None:
    task = ArcTask(
        "tile_bad",
        "unit",
        "train",
        [ArcPair([[1, 0]], [[1, 0, 1]])],
        [ArcPair([[1, 0]], [[1, 0, 1]])],
    )
    candidates = _propose(task)
    assert all(candidate.trace_graph.nodes[0].operator != "tile_pattern" for candidate in candidates)


def test_plan4_proposes_mask_tile_pattern() -> None:
    task = ArcTask(
        "mask_tile",
        "unit",
        "train",
        [
            ArcPair(
                [[0, 7], [7, 0]],
                [[0, 0, 0, 7], [0, 0, 7, 0], [0, 7, 0, 0], [7, 0, 0, 0]],
            )
        ],
        [ArcPair([[0, 2], [2, 0]], [[0, 0, 0, 2], [0, 0, 2, 0], [0, 2, 0, 0], [2, 0, 0, 0]])],
    )
    candidates = _propose(task)
    mask_tiles = [candidate for candidate in candidates if candidate.trace_graph.nodes[0].operator == "mask_tile_pattern"]
    assert mask_tiles
    assert any(verify_candidate(task, candidate).exact_train_consistency == 1.0 for candidate in mask_tiles)
