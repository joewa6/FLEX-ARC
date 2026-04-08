from __future__ import annotations

from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.proposer.dsl_program_proposer import DSLProgramProposer
from flex_arc.proposer.verification import verify_candidate
from flex_arc.schema.library import rank_schema_candidates


def _propose(task: ArcTask):
    parse_summary = {"parse_id": "p0", "object_count": 2}
    return DSLProgramProposer(max_candidates_per_schema=12, max_total_candidates=120).propose(
        task=task,
        parse_summary=parse_summary,
        schema_hints=rank_schema_candidates(task, parse_summary, top_k=8),
    )


def test_plan4_proposes_component_translate() -> None:
    task = ArcTask(
        "move",
        "unit",
        "train",
        [ArcPair([[0, 1, 0], [0, 0, 0]], [[0, 0, 0], [0, 1, 0]])],
        [ArcPair([[0, 1, 0], [0, 0, 0]], [[0, 0, 0], [0, 1, 0]])],
    )
    candidates = _propose(task)
    translations = [candidate for candidate in candidates if candidate.trace_graph.nodes[0].operator in {"translate", "translate_mask"}]
    assert translations
    assert any(verify_candidate(task, candidate).exact_train_consistency == 1.0 for candidate in translations)


def test_plan4_translate_candidate_count_is_not_starved() -> None:
    task = ArcTask(
        "move_many",
        "unit",
        "train",
        [ArcPair([[0, 1, 0], [0, 0, 0], [0, 2, 0]], [[0, 0, 0], [0, 1, 0], [0, 2, 0]])],
        [ArcPair([[0, 1, 0], [0, 0, 0], [0, 2, 0]], [[0, 0, 0], [0, 1, 0], [0, 2, 0]])],
    )
    candidates = _propose(task)
    translations = [candidate for candidate in candidates if candidate.trace_graph.nodes[0].operator in {"translate", "translate_mask"}]
    assert len(translations) >= 12
