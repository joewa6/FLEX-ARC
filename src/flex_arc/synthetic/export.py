from __future__ import annotations

from pathlib import Path

from flex_arc.synthetic.base import make_synthetic_tasks
from flex_arc.utils.serialization import write_jsonl


def export_synthetic_tasks(path: str | Path, *, limit: int | None = None) -> Path:
    path = Path(path)
    write_jsonl(path, [task.to_dict() for task in make_synthetic_tasks(limit)])
    return path
