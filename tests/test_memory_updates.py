from __future__ import annotations

from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.search.baseline_plus import run_baseline_plus_search


def test_baseline_plus_writes_memory_for_solved_task(tmp_path) -> None:
    task = ArcTask("copy", "unit", "train", [ArcPair([[1]], [[1]])], [ArcPair([[2]], [[2]])])
    cfg = {
        "model": {"max_candidate_parses": 2},
        "memory": {"root": str(tmp_path), "updates_enabled": True, "schema_enabled": True, "trace_enabled": True},
    }
    artifacts = run_baseline_plus_search(task, cfg)
    assert artifacts.memory_updates
    assert (tmp_path / "traces.jsonl").exists()
    assert (tmp_path / "schemas.jsonl").exists()

