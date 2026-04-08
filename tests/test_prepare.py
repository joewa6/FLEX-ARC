from __future__ import annotations

import json
from pathlib import Path

from flex_arc.data.loader import load_tasks
from flex_arc.data.prepare import prepare_dataset


def _write_task(path: Path, value: int) -> None:
    payload = {
        "train": [{"input": [[value]], "output": [[value]]}],
        "test": [{"input": [[value]], "output": [[value]]}],
    }
    path.write_text(json.dumps(payload))


def test_prepare_dataset_writes_canonical_jsonl(tmp_path: Path) -> None:
    raw = tmp_path / "raw" / "arc_agi_1" / "data"
    (raw / "training").mkdir(parents=True)
    (raw / "evaluation").mkdir(parents=True)
    for idx in range(4):
        _write_task(raw / "training" / f"task_{idx}.json", idx)
    _write_task(raw / "evaluation" / "eval_0.json", 1)

    counts = prepare_dataset("arc_agi_1", tmp_path / "raw", tmp_path / "processed", validation_fraction=0.25, seed=0)
    assert counts == {"train": 3, "validation": 1, "public_evaluation": 1}
    tasks = load_tasks("arc_agi_1", "train", tmp_path / "processed")
    assert len(tasks) == 3
    assert tasks[0].dataset == "arc_agi_1"

