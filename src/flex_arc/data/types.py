from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

Grid = list[list[int]]


def validate_grid(grid: Grid) -> Grid:
    if not isinstance(grid, list) or not grid or not all(isinstance(row, list) for row in grid):
        raise ValueError("Grid must be a non-empty list of rows")
    height = len(grid)
    width = len(grid[0])
    if width == 0:
        raise ValueError("Grid rows must be non-empty")
    if height > 30 or width > 30:
        raise ValueError(f"ARC grid must be <= 30x30, got {height}x{width}")
    for row in grid:
        if len(row) != width:
            raise ValueError("Grid must be rectangular")
        for value in row:
            if not isinstance(value, int) or not 0 <= value <= 9:
                raise ValueError(f"Grid values must be integers in [0, 9], got {value!r}")
    return grid


@dataclass(frozen=True)
class ArcPair:
    input: Grid
    output: Grid | None = None

    def __post_init__(self) -> None:
        validate_grid(self.input)
        if self.output is not None:
            validate_grid(self.output)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ArcPair":
        return cls(input=data["input"], output=data.get("output"))


@dataclass(frozen=True)
class ArcTask:
    task_id: str
    dataset: str
    split: str
    train_pairs: list[ArcPair]
    test_pairs: list[ArcPair]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.task_id:
            raise ValueError("task_id is required")
        if not self.train_pairs:
            raise ValueError("ARC task must contain at least one train pair")
        if not self.test_pairs:
            raise ValueError("ARC task must contain at least one test pair")

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "dataset": self.dataset,
            "split": self.split,
            "train_pairs": [p.to_dict() for p in self.train_pairs],
            "test_pairs": [p.to_dict() for p in self.test_pairs],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ArcTask":
        return cls(
            task_id=data["task_id"],
            dataset=data["dataset"],
            split=data["split"],
            train_pairs=[ArcPair.from_dict(p) for p in data["train_pairs"]],
            test_pairs=[ArcPair.from_dict(p) for p in data["test_pairs"]],
            metadata=data.get("metadata", {}),
        )

    @classmethod
    def from_arc_json(
        cls,
        task_id: str,
        dataset: str,
        split: str,
        raw: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> "ArcTask":
        return cls(
            task_id=task_id,
            dataset=dataset,
            split=split,
            train_pairs=[ArcPair.from_dict(pair) for pair in raw["train"]],
            test_pairs=[ArcPair.from_dict(pair) for pair in raw["test"]],
            metadata=metadata or {},
        )

