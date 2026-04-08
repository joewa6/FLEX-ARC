from __future__ import annotations

from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.search.baseline_plus import run_baseline_plus_search


def test_baseline_plus_search_stops_on_exact_fit() -> None:
    task = ArcTask("copy", "unit", "train", [ArcPair([[1]], [[1]])], [ArcPair([[2]], [[2]])])
    artifacts = run_baseline_plus_search(task, {"model": {"max_candidate_parses": 2}, "memory": {"updates_enabled": False}})
    assert artifacts.result.explanation is not None
    assert artifacts.result.consistency is not None
    assert artifacts.result.consistency.exact_train_consistency == 1.0
    assert artifacts.result.explanation.test_predictions == [[[2]]]
    assert artifacts.parse_summaries
    assert artifacts.candidate_rows
    assert artifacts.search_rows

