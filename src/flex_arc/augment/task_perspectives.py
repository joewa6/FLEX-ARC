from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from flex_arc.augment.grid_transforms import GridTransform, apply_grid_transform, inverse_grid_transform
from flex_arc.data.types import ArcPair, ArcTask


@dataclass(frozen=True)
class TaskPerspective:
    name: str
    task: ArcTask
    transform: GridTransform
    inverse: GridTransform
    metadata: dict[str, Any]


def transform_task(task: ArcTask, transform: GridTransform, *, name: str | None = None) -> TaskPerspective:
    def transform_pair(pair: ArcPair) -> ArcPair:
        return ArcPair(
            input=apply_grid_transform(pair.input, transform),
            output=apply_grid_transform(pair.output, transform) if pair.output is not None else None,
        )

    transformed = ArcTask(
        task_id=f"{task.task_id}:{name or transform.name}",
        dataset=task.dataset,
        split=task.split,
        train_pairs=[transform_pair(pair) for pair in task.train_pairs],
        test_pairs=[transform_pair(pair) for pair in task.test_pairs],
        metadata={**task.metadata, "perspective": name or transform.name},
    )
    return TaskPerspective(name or transform.name, transformed, transform, inverse_grid_transform(transform), {"source_task_id": task.task_id})


def generate_task_perspectives(task: ArcTask, config: dict[str, Any] | None = None) -> list[TaskPerspective]:
    config = config or {}
    perspectives = [transform_task(task, GridTransform("identity", {}), name="identity")]
    if not config.get("enabled", False):
        return perspectives
    max_perspectives = int(config.get("max_perspectives", 4))
    if config.get("dihedral", False):
        for k in (1, 2, 3):
            perspectives.append(transform_task(task, GridTransform("rotate", {"k": k}), name=f"rotate_{k}"))
            if len(perspectives) >= max_perspectives:
                return perspectives
        for axis in ("horizontal", "vertical"):
            perspectives.append(transform_task(task, GridTransform("reflect", {"axis": axis}), name=f"reflect_{axis}"))
            if len(perspectives) >= max_perspectives:
                return perspectives
    return perspectives[:max_perspectives]
