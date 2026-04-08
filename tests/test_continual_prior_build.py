from __future__ import annotations

from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.training.continual import run_continual_prior_build
from flex_arc.utils.serialization import write_jsonl


def test_continual_prior_build_writes_gated_memory_artifacts(tmp_path) -> None:
    processed = tmp_path / "processed" / "unit"
    task = ArcTask(
        "copy",
        "unit",
        "train",
        [ArcPair([[1]], [[1]])],
        [ArcPair([[2]], [[2]])],
    )
    write_jsonl(processed / "train.jsonl", [task.to_dict()])
    cfg = {
        "seed": 0,
        "data": {"dataset": "unit", "processed_root": str(tmp_path / "processed"), "eval_split": "train"},
        "model": {"solver": "baseline_plus", "max_candidate_parses": 2},
        "search": {"max_steps": 10, "retrieval_top_k": 3, "dead_copy_penalty": 0.5},
        "memory": {"root": str(tmp_path / "cache_memory"), "updates_enabled": True, "schema_enabled": True, "trace_enabled": True},
        "continual": {
            "name": "unit_prior_build",
            "output_dir": str(tmp_path / "runs"),
            "memory_output_root": str(tmp_path / "memory"),
            "train_split": "train",
            "task_limit": 1,
            "episodes": 1,
            "attempts_per_task": 1,
            "checkpoint_every": 0,
            "write_reasoning_memory": False,
        },
        "memory_policy": {"min_consistency": 0.0},
    }
    run_dir = run_continual_prior_build(cfg)
    assert (run_dir / "summary.json").exists()
    assert (tmp_path / "memory" / "episodes" / "episodes.jsonl").exists()
    assert (tmp_path / "memory" / "schema_stats" / "schema_stats.jsonl").exists()
    assert (tmp_path / "memory" / "trace_fragments" / "trace_fragments.jsonl").exists()
