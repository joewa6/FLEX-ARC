from __future__ import annotations

from flex_arc.data.types import ArcPair, ArcTask


def _task(task_id: str, family: str, train_pairs: list[ArcPair], test_pairs: list[ArcPair]) -> ArcTask:
    return ArcTask(
        task_id=task_id,
        dataset="synthetic_plan6",
        split="train",
        train_pairs=train_pairs,
        test_pairs=test_pairs,
        metadata={"synthetic_family": family},
    )


def make_weak_family_synthetic_tasks(limit: int | None = None) -> list[ArcTask]:
    tasks = [
        _task(
            "plan6_recolor_color",
            "recolor_like",
            [
                ArcPair([[1, 0], [1, 0]], [[2, 0], [2, 0]]),
                ArcPair([[0, 1], [1, 0]], [[0, 2], [2, 0]]),
            ],
            [ArcPair([[1, 1], [0, 0]], [[2, 2], [0, 0]])],
        ),
        _task(
            "plan6_recolor_top_component",
            "recolor_like",
            [
                ArcPair([[1, 0], [0, 0], [1, 0]], [[2, 0], [0, 0], [1, 0]]),
                ArcPair([[0, 1], [0, 0], [0, 1]], [[0, 2], [0, 0], [0, 1]]),
            ],
            [ArcPair([[1, 0], [0, 0], [1, 0]], [[2, 0], [0, 0], [1, 0]])],
        ),
        _task(
            "plan6_crop_nonzero_bbox",
            "crop_like",
            [
                ArcPair([[0, 0, 0], [0, 3, 4], [0, 0, 0]], [[3, 4]]),
                ArcPair([[0, 5, 0], [0, 6, 0], [0, 0, 0]], [[5], [6]]),
            ],
            [ArcPair([[0, 7, 8], [0, 0, 0], [0, 0, 0]], [[7, 8]])],
        ),
        _task(
            "plan6_crop_component_bbox",
            "crop_like",
            [
                ArcPair([[0, 1, 1], [0, 1, 1], [0, 0, 0]], [[1, 1], [1, 1]]),
                ArcPair([[0, 0, 0], [2, 2, 0], [2, 2, 0]], [[2, 2], [2, 2]]),
            ],
            [ArcPair([[0, 3, 3], [0, 3, 3], [0, 0, 0]], [[3, 3], [3, 3]])],
        ),
        _task(
            "plan6_translate_down",
            "translate_like",
            [
                ArcPair([[0, 1, 0], [0, 0, 0], [0, 0, 0]], [[0, 0, 0], [0, 1, 0], [0, 0, 0]]),
                ArcPair([[0, 2, 0], [0, 0, 0], [0, 0, 0]], [[0, 0, 0], [0, 2, 0], [0, 0, 0]]),
            ],
            [ArcPair([[0, 3, 0], [0, 0, 0], [0, 0, 0]], [[0, 0, 0], [0, 3, 0], [0, 0, 0]])],
        ),
        _task(
            "plan6_translate_right",
            "translate_like",
            [
                ArcPair([[1, 0, 0], [0, 0, 0]], [[0, 1, 0], [0, 0, 0]]),
                ArcPair([[2, 0, 0], [0, 0, 0]], [[0, 2, 0], [0, 0, 0]]),
            ],
            [ArcPair([[3, 0, 0], [0, 0, 0]], [[0, 3, 0], [0, 0, 0]])],
        ),
        _task(
            "plan6_tile_whole",
            "tile_like",
            [
                ArcPair([[1, 0]], [[1, 0, 1, 0]]),
                ArcPair([[2, 0]], [[2, 0, 2, 0]]),
            ],
            [ArcPair([[3, 0]], [[3, 0, 3, 0]])],
        ),
        _task(
            "plan6_tile_bbox",
            "tile_like",
            [
                ArcPair([[0, 4], [0, 0]], [[4, 4], [4, 4]]),
                ArcPair([[0, 5], [0, 0]], [[5, 5], [5, 5]]),
            ],
            [ArcPair([[0, 6], [0, 0]], [[6, 6], [6, 6]])],
        ),
        _task(
            "plan6_delete_color",
            "delete_or_isolate_like",
            [
                ArcPair([[1, 2], [2, 0]], [[1, 0], [0, 0]]),
                ArcPair([[3, 2], [0, 2]], [[3, 0], [0, 0]]),
            ],
            [ArcPair([[4, 2], [2, 0]], [[4, 0], [0, 0]])],
        ),
        _task(
            "plan6_constant_fill",
            "constant_fill_like",
            [
                ArcPair([[1, 0], [0, 1]], [[7, 7, 7]]),
                ArcPair([[2, 2], [0, 0]], [[7, 7, 7]]),
            ],
            [ArcPair([[3, 0], [0, 3]], [[7, 7, 7]])],
        ),
    ]
    return tasks[:limit] if limit is not None else tasks
