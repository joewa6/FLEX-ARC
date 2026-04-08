from __future__ import annotations

from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.evaluation.evaluator import evaluate_tasks


def test_evaluator_computes_metrics() -> None:
    task = ArcTask(
        "copy",
        "unit",
        "validation",
        [ArcPair([[1]], [[1]])],
        [ArcPair([[2]], [[2]])],
    )
    metrics, rows = evaluate_tasks([task])
    assert rows[0]["task_solved"] is True
    assert metrics["exact_task_solve_rate"] == 1.0
