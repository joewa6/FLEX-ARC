from __future__ import annotations

import json
from pathlib import Path

from flex_arc.analysis.errors import summarize_errors
from flex_arc.data.prepare import prepare_dataset
from flex_arc.evaluation.evaluator import run_evaluation


def _write_task(path: Path, value: int) -> None:
    payload = {"train": [{"input": [[value]], "output": [[value]]}], "test": [{"input": [[value]], "output": [[value]]}]}
    path.write_text(json.dumps(payload))


def test_prepare_evaluate_analysis_smoke(tmp_path: Path) -> None:
    raw = tmp_path / "raw" / "arc_agi_1" / "data"
    (raw / "training").mkdir(parents=True)
    (raw / "evaluation").mkdir(parents=True)
    for idx in range(4):
        _write_task(raw / "training" / f"task_{idx}.json", idx)
    _write_task(raw / "evaluation" / "eval_0.json", 1)
    prepare_dataset("arc_agi_1", tmp_path / "raw", tmp_path / "processed", validation_fraction=0.25)
    run = run_evaluation(
        {
            "data": {"dataset": "arc_agi_1", "processed_root": str(tmp_path / "processed"), "eval_split": "validation"},
            "model": {"solver": "baseline_plus", "max_candidate_parses": 2},
            "memory": {"root": str(tmp_path / "memory"), "updates_enabled": False},
            "run": {"output_dir": str(tmp_path / "runs"), "name": "smoke"},
        }
    )
    assert (run / "parse_summaries.jsonl").exists()
    assert (run / "candidate_explanations.jsonl").exists()
    assert (run / "search_summary.jsonl").exists()
    summary = summarize_errors(run)
    assert "failed_tasks" in summary
