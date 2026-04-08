from __future__ import annotations

import pytest

from flex_arc.data.types import ArcPair, ArcTask, validate_grid


def test_validate_grid_rejects_ragged() -> None:
    with pytest.raises(ValueError):
        validate_grid([[1], [1, 2]])


def test_arc_task_roundtrip() -> None:
    task = ArcTask(
        task_id="demo",
        dataset="unit",
        split="train",
        train_pairs=[ArcPair([[1]], [[2]])],
        test_pairs=[ArcPair([[3]], [[4]])],
        metadata={"x": 1},
    )
    assert ArcTask.from_dict(task.to_dict()) == task

