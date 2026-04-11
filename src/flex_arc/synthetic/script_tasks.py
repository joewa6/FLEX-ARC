from __future__ import annotations

from flex_arc.data.types import ArcPair, ArcTask


def _task(task_id: str, family: str, steps: list[dict], train_pairs: list[ArcPair], test_pairs: list[ArcPair], validation_fraction: float) -> ArcTask:
    return ArcTask(
        task_id=task_id,
        dataset="synthetic_plan7",
        split="train",
        train_pairs=train_pairs,
        test_pairs=test_pairs,
        metadata={
            "script_family": family,
            "script_steps": steps,
            "validation_fraction": validation_fraction,
        },
    )


def make_script_synthetic_tasks(*, per_family: int = 8, validation_fraction: float = 0.2) -> list[ArcTask]:
    tasks: list[ArcTask] = []
    for idx in range(per_family):
        src = 1 + (idx % 4)
        tgt = 6 + (idx % 3)
        tasks.append(
            _task(
                f"plan7_recolor_{idx:02d}",
                "recolor",
                [{"edit": "recolor", "params": {"source": src, "target": tgt}}],
                [
                    ArcPair([[src, 0, 0], [0, src, 0], [0, 0, 0]], [[tgt, 0, 0], [0, tgt, 0], [0, 0, 0]]),
                    ArcPair([[0, src, 0], [0, 0, 0], [src, 0, 0]], [[0, tgt, 0], [0, 0, 0], [tgt, 0, 0]]),
                ],
                [ArcPair([[src, src, 0], [0, 0, 0], [0, 0, 0]], [[tgt, tgt, 0], [0, 0, 0], [0, 0, 0]])],
                validation_fraction,
            )
        )
        color = 2 + (idx % 4)
        tasks.append(
            _task(
                f"plan7_translate_{idx:02d}",
                "translate",
                [{"edit": "translate", "params": {"dr": 1, "dc": 1}}],
                [
                    ArcPair([[color, 0, 0, 0], [color, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], [[0, 0, 0, 0], [0, color, 0, 0], [0, color, 0, 0], [0, 0, 0, 0]]),
                    ArcPair([[0, color, 0, 0], [0, color, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], [[0, 0, 0, 0], [0, 0, color, 0], [0, 0, color, 0], [0, 0, 0, 0]]),
                ],
                [ArcPair([[color, color, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], [[0, 0, 0, 0], [0, color, color, 0], [0, 0, 0, 0], [0, 0, 0, 0]])],
                validation_fraction,
            )
        )
        crop_color = 3 + (idx % 4)
        tasks.append(
            _task(
                f"plan7_crop_{idx:02d}",
                "crop",
                [{"edit": "crop", "params": {"background": 0}}],
                [
                    ArcPair([[0, 0, 0, 0], [0, crop_color, crop_color, 0], [0, crop_color, crop_color, 0], [0, 0, 0, 0]], [[crop_color, crop_color], [crop_color, crop_color]]),
                    ArcPair([[0, 0, 0], [0, crop_color, 0], [0, crop_color, 0], [0, 0, 0]], [[crop_color], [crop_color]]),
                ],
                [ArcPair([[0, 0, 0], [0, crop_color, crop_color], [0, crop_color, crop_color]], [[crop_color, crop_color], [crop_color, crop_color]])],
                validation_fraction,
            )
        )
        tile_color = 1 + (idx % 5)
        tasks.append(
            _task(
                f"plan7_tile_{idx:02d}",
                "tile",
                [{"edit": "tile", "params": {"rows": 2, "cols": 2}}],
                [
                    ArcPair([[tile_color, 0]], [[tile_color, 0, tile_color, 0], [tile_color, 0, tile_color, 0]]),
                    ArcPair([[0, tile_color]], [[0, tile_color, 0, tile_color], [0, tile_color, 0, tile_color]]),
                ],
                [ArcPair([[tile_color, tile_color]], [[tile_color, tile_color, tile_color, tile_color], [tile_color, tile_color, tile_color, tile_color]])],
                validation_fraction,
            )
        )
        keep = 4 + (idx % 3)
        drop = 8 - (idx % 3)
        tasks.append(
            _task(
                f"plan7_delete_{idx:02d}",
                "delete",
                [{"edit": "delete", "params": {"color": drop, "fill": 0}}],
                [
                    ArcPair([[keep, drop, 0], [0, drop, 0], [0, 0, keep]], [[keep, 0, 0], [0, 0, 0], [0, 0, keep]]),
                    ArcPair([[drop, keep, 0], [0, drop, 0], [keep, 0, 0]], [[0, keep, 0], [0, 0, 0], [keep, 0, 0]]),
                ],
                [ArcPair([[keep, drop, keep], [0, 0, 0], [drop, 0, 0]], [[keep, 0, keep], [0, 0, 0], [0, 0, 0]])],
                validation_fraction,
            )
        )
        compose_src = 2 + (idx % 4)
        compose_tgt = 7 + (idx % 2)
        tasks.append(
            _task(
                f"plan7_crop_recolor_{idx:02d}",
                "crop_recolor",
                [
                    {"edit": "crop", "params": {"background": 0}},
                    {"edit": "recolor", "params": {"source": compose_src, "target": compose_tgt}},
                ],
                [
                    ArcPair([[0, 0, 0, 0], [0, compose_src, compose_src, 0], [0, compose_src, compose_src, 0], [0, 0, 0, 0]], [[compose_tgt, compose_tgt], [compose_tgt, compose_tgt]]),
                    ArcPair([[0, compose_src, 0], [0, compose_src, 0], [0, 0, 0]], [[compose_tgt], [compose_tgt]]),
                ],
                [ArcPair([[0, 0, 0], [0, compose_src, compose_src], [0, 0, 0]], [[compose_tgt, compose_tgt]])],
                validation_fraction,
            )
        )
        move_color = 1 + (idx % 4)
        tasks.append(
            _task(
                f"plan7_crop_translate_{idx:02d}",
                "crop_translate",
                [
                    {"edit": "crop", "params": {"background": 0}},
                    {"edit": "translate", "params": {"dr": 1, "dc": 0}},
                ],
                [
                    ArcPair([[0, 0, 0], [0, move_color, 0], [0, move_color, 0], [0, 0, 0]], [[0], [move_color], [move_color]]),
                    ArcPair([[0, move_color, move_color, 0], [0, 0, 0, 0], [0, 0, 0, 0]], [[0, 0], [move_color, move_color], [0, 0]]),
                ],
                [ArcPair([[0, move_color, 0], [0, 0, 0], [0, 0, 0]], [[0], [move_color], [0]])],
                validation_fraction,
            )
        )
        iso_color = 2 + (idx % 5)
        iso_tgt = 8 - (idx % 2)
        tasks.append(
            _task(
                f"plan7_delete_recolor_{idx:02d}",
                "delete_recolor",
                [
                    {"edit": "delete", "params": {"color": 9, "fill": 0}},
                    {"edit": "recolor", "params": {"source": iso_color, "target": iso_tgt}},
                ],
                [
                    ArcPair([[iso_color, 9, 0], [0, 9, 0], [0, 0, iso_color]], [[iso_tgt, 0, 0], [0, 0, 0], [0, 0, iso_tgt]]),
                    ArcPair([[9, iso_color, 0], [0, 9, 0], [iso_color, 0, 0]], [[0, iso_tgt, 0], [0, 0, 0], [iso_tgt, 0, 0]]),
                ],
                [ArcPair([[iso_color, 9, iso_color], [0, 0, 0], [9, 0, 0]], [[iso_tgt, 0, iso_tgt], [0, 0, 0], [0, 0, 0]])],
                validation_fraction,
            )
        )
        tile_src = 3 + (idx % 3)
        tile_tgt = 6 + (idx % 3)
        tasks.append(
            _task(
                f"plan7_tile_recolor_{idx:02d}",
                "tile_recolor",
                [
                    {"edit": "tile", "params": {"rows": 2, "cols": 2}},
                    {"edit": "recolor", "params": {"source": tile_src, "target": tile_tgt}},
                ],
                [
                    ArcPair([[tile_src, 0]], [[tile_tgt, 0, tile_tgt, 0], [tile_tgt, 0, tile_tgt, 0]]),
                    ArcPair([[0, tile_src]], [[0, tile_tgt, 0, tile_tgt], [0, tile_tgt, 0, tile_tgt]]),
                ],
                [ArcPair([[tile_src, tile_src]], [[tile_tgt, tile_tgt, tile_tgt, tile_tgt], [tile_tgt, tile_tgt, tile_tgt, tile_tgt]])],
                validation_fraction,
            )
        )
        swap_src = 1 + (idx % 4)
        swap_tgt = 5 + (idx % 4)
        tasks.append(
            _task(
                f"plan7_recolor_crop_{idx:02d}",
                "recolor_crop",
                [
                    {"edit": "recolor", "params": {"source": swap_src, "target": swap_tgt}},
                    {"edit": "crop", "params": {"background": 0}},
                ],
                [
                    ArcPair([[0, swap_src, 0], [swap_src, swap_tgt, swap_src], [0, swap_src, 0]], [[swap_tgt]]),
                    ArcPair([[0, swap_src, 0, 0], [swap_src, swap_tgt, swap_tgt, swap_src], [0, swap_src, 0, 0]], [[swap_tgt, swap_tgt]]),
                ],
                [ArcPair([[0, swap_src, 0], [swap_src, swap_tgt, 0], [0, 0, 0]], [[swap_tgt]])],
                validation_fraction,
            )
        )
    return tasks
