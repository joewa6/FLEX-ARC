from __future__ import annotations

from flex_arc.data.types import ArcTask
from flex_arc.evaluation.diagnostics import make_diagnostic_tasks


def make_synthetic_tasks(limit: int | None = None) -> list[ArcTask]:
    tasks = make_diagnostic_tasks()
    return tasks[:limit] if limit is not None else tasks
