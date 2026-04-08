from __future__ import annotations

from pathlib import Path

from flex_arc.data.types import ArcTask
from flex_arc.utils.serialization import read_jsonl


def load_tasks(
    dataset: str,
    split: str,
    processed_root: str | Path = "data/processed",
    *,
    limit: int | None = None,
) -> list[ArcTask]:
    path = Path(processed_root) / dataset / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Prepared split not found at {path}. Run data prepare first.")
    rows = read_jsonl(path)
    if limit is not None:
        rows = rows[:limit]
    return [ArcTask.from_dict(row) for row in rows]
