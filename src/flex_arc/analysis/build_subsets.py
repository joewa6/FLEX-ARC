from __future__ import annotations

from pathlib import Path

from flex_arc.data.loader import load_tasks
from flex_arc.data.types import ArcTask
from flex_arc.schema.library import task_feature_flags
from flex_arc.utils.serialization import write_json, write_jsonl


def _colors(grid: list[list[int]]) -> set[int]:
    return {value for row in grid for value in row}


def _is_recolor_like(task: ArcTask) -> bool:
    flags = task_feature_flags(task)
    return flags["same_shape"] and any(pair.output is not None and _colors(pair.input) != _colors(pair.output) for pair in task.train_pairs)


def _is_crop_like(task: ArcTask) -> bool:
    return task_feature_flags(task)["cropped"]


def _is_tile_like(task: ArcTask) -> bool:
    return task_feature_flags(task)["tiled"] and not task_feature_flags(task)["same_shape"]


def _is_translate_like(task: ArcTask) -> bool:
    flags = task_feature_flags(task)
    if not flags["same_shape"]:
        return False
    return any(pair.output is not None and _colors(pair.input) == _colors(pair.output) and pair.input != pair.output for pair in task.train_pairs)


def build_subset_manifests(
    *,
    dataset: str = "arc_agi_1",
    split: str = "train",
    processed_root: str | Path = "data/processed",
    output_dir: str | Path = "outputs/reports/subsets",
    limit: int | None = None,
) -> Path:
    tasks = load_tasks(dataset, split, processed_root, limit=limit)
    output_dir = Path(output_dir)
    subset_specs = {
        "recolor_subset": _is_recolor_like,
        "crop_subset": _is_crop_like,
        "translate_subset": _is_translate_like,
        "tile_subset": _is_tile_like,
    }
    summary = {}
    for name, predicate in subset_specs.items():
        selected = [task for task in tasks if predicate(task)]
        write_jsonl(output_dir / f"{name}.jsonl", [task.to_dict() for task in selected])
        summary[name] = {"count": len(selected), "task_ids": [task.task_id for task in selected]}
    write_json(output_dir / "summary.json", summary)
    return output_dir
