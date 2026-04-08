from __future__ import annotations

from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.evaluation.diagnostics import make_diagnostic_tasks
from flex_arc.evaluation.evaluator import evaluate_tasks
from flex_arc.perception.handcrafted import HandcraftedObjectProposer
from flex_arc.perception.summary import summarize_worlds
from flex_arc.proposer.dsl_program_proposer import DSLProgramProposer
from flex_arc.schema.library import rank_schema_candidates


def test_dsl_proposer_generates_valid_recolor_candidate() -> None:
    task = ArcTask(
        "recolor",
        "unit",
        "train",
        [ArcPair([[0, 1]], [[0, 2]])],
        [ArcPair([[1, 0]], [[2, 0]])],
    )
    worlds = HandcraftedObjectProposer().propose(task.train_pairs[0].input)
    parse_summary = summarize_worlds(task.task_id, worlds)[0]
    candidates = DSLProgramProposer().propose(
        task=task,
        parse_summary=parse_summary,
        schema_hints=rank_schema_candidates(task, parse_summary, top_k=6),
    )
    assert candidates
    assert any(candidate.metadata.get("trace_id") in {"color_map", "recolor_color"} for candidate in candidates)


def test_baseline_plus_proposer_solves_diagnostics_without_fallback() -> None:
    cfg = {
        "model": {"solver": "baseline_plus_proposer", "max_candidate_parses": 4},
        "search": {"max_steps": 80, "retrieval_top_k": 8, "beam_width": 8, "dead_copy_penalty": 1.0, "fallback_penalty": 0.75},
        "proposer": {"max_total_candidates": 80, "max_candidates_per_schema": 16},
        "memory": {"updates_enabled": False},
    }
    metrics, rows = evaluate_tasks(make_diagnostic_tasks(), solver_name="baseline_plus_proposer", config=cfg)
    assert metrics["exact_train_pair_consistency_rate"] == 1.0
    assert metrics["dead_copy_trace_rate"] == 0.0
    assert metrics["fallback_trace_rate"] == 0.0
    assert all(row["selected_candidate_source"] == "symbolic" for row in rows)
