from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from flex_arc.data.types import ArcPair, ArcTask, Grid
from flex_arc.operators.library import extract_nonzero_bbox
from flex_arc.traces.types import TraceGraph, TraceNode


class Solver(Protocol):
    name: str

    def predict(self, task: ArcTask, grid: Grid) -> Grid: ...

    def train_consistency(self, task: ArcTask) -> float: ...

    def compactness(self) -> float: ...


def _shape(grid: Grid) -> tuple[int, int]:
    return len(grid), len(grid[0])


def _color_histogram(grid: Grid) -> Counter[int]:
    return Counter(value for row in grid for value in row)


def _fill_grid(height: int, width: int, value: int) -> Grid:
    return [[value for _ in range(width)] for _ in range(height)]


def _grid_distance(a: Grid, b: Grid) -> float:
    ah, aw = _shape(a)
    bh, bw = _shape(b)
    dist = abs(ah - bh) + abs(aw - bw)
    ca, cb = _color_histogram(a), _color_histogram(b)
    for color in range(10):
        dist += abs(ca[color] - cb[color])
    return float(dist)


class CopyInputSolver:
    name = "copy_input"

    def predict(self, task: ArcTask, grid: Grid) -> Grid:
        return [row[:] for row in grid]

    def train_consistency(self, task: ArcTask) -> float:
        return sum(1 for pair in task.train_pairs if pair.input == pair.output) / len(task.train_pairs)

    def compactness(self) -> float:
        return 1.0


class ModeFillSolver:
    name = "most_common_train_output_shape_fill"

    def __init__(self, task: ArcTask) -> None:
        outputs = [pair.output for pair in task.train_pairs if pair.output is not None]
        shape = Counter(_shape(grid) for grid in outputs).most_common(1)[0][0]
        color = Counter(value for grid in outputs for row in grid for value in row).most_common(1)[0][0]
        self.height, self.width = shape
        self.color = color

    def predict(self, task: ArcTask, grid: Grid) -> Grid:
        return _fill_grid(self.height, self.width, self.color)

    def train_consistency(self, task: ArcTask) -> float:
        return sum(1 for pair in task.train_pairs if self.predict(task, pair.input) == pair.output) / len(task.train_pairs)

    def compactness(self) -> float:
        return 1.0


class NearestNeighborSolver:
    name = "nearest_neighbor_by_shape_histogram"

    def predict(self, task: ArcTask, grid: Grid) -> Grid:
        pair = min(task.train_pairs, key=lambda p: _grid_distance(p.input, grid))
        assert pair.output is not None
        return [row[:] for row in pair.output]

    def train_consistency(self, task: ArcTask) -> float:
        correct = 0
        for pair in task.train_pairs:
            others = [p for p in task.train_pairs if p is not pair]
            if not others:
                pred = pair.output
            else:
                proxy_task = ArcTask(task.task_id, task.dataset, task.split, others, [pair], task.metadata)
                pred = self.predict(proxy_task, pair.input)
            correct += int(pred == pair.output)
        return correct / len(task.train_pairs)

    def compactness(self) -> float:
        return 2.0


class ColorMapSolver:
    name = "consistent_color_map"

    def __init__(self, task: ArcTask) -> None:
        self.mapping: dict[int, int] | None = self._infer(task)

    def _infer(self, task: ArcTask) -> dict[int, int] | None:
        mapping: dict[int, int] = {}
        for pair in task.train_pairs:
            if pair.output is None or _shape(pair.input) != _shape(pair.output):
                return None
            for row_in, row_out in zip(pair.input, pair.output):
                for a, b in zip(row_in, row_out):
                    if a in mapping and mapping[a] != b:
                        return None
                    mapping[a] = b
        return mapping

    def predict(self, task: ArcTask, grid: Grid) -> Grid:
        if self.mapping is None:
            return [row[:] for row in grid]
        return [[self.mapping.get(value, value) for value in row] for row in grid]

    def train_consistency(self, task: ArcTask) -> float:
        if self.mapping is None:
            return 0.0
        return sum(1 for pair in task.train_pairs if self.predict(task, pair.input) == pair.output) / len(task.train_pairs)

    def compactness(self) -> float:
        return 1.0 + (len(self.mapping or {}) / 10.0)


class CropNonzeroSolver:
    name = "crop_nonzero_bbox"

    def __init__(self, background: int = 0) -> None:
        self.background = background

    def predict(self, task: ArcTask, grid: Grid) -> Grid:
        return extract_nonzero_bbox(grid, {"background": self.background})

    def train_consistency(self, task: ArcTask) -> float:
        return sum(1 for pair in task.train_pairs if self.predict(task, pair.input) == pair.output) / len(task.train_pairs)

    def compactness(self) -> float:
        return 2.0


@dataclass
class HybridSymbolicSolver:
    name: str = "hybrid_symbolic"
    selected: Solver | None = None

    def fit(self, task: ArcTask) -> "HybridSymbolicSolver":
        candidates: list[Solver] = [
            CopyInputSolver(),
            ModeFillSolver(task),
            NearestNeighborSolver(),
            ColorMapSolver(task),
            CropNonzeroSolver(background=0),
        ]
        self.selected = max(candidates, key=lambda solver: (solver.train_consistency(task), -solver.compactness()))
        return self

    def predict(self, task: ArcTask, grid: Grid) -> Grid:
        if self.selected is None:
            self.fit(task)
        assert self.selected is not None
        return self.selected.predict(task, grid)

    def train_consistency(self, task: ArcTask) -> float:
        if self.selected is None:
            self.fit(task)
        assert self.selected is not None
        return self.selected.train_consistency(task)

    def compactness(self) -> float:
        return self.selected.compactness() if self.selected is not None else 0.0

    def trace(self) -> TraceGraph:
        name = self.selected.name if self.selected is not None else "unfit"
        op = {
            "copy_input": "copy",
            "consistent_color_map": "color_map",
            "crop_nonzero_bbox": "extract_nonzero_bbox",
        }.get(name, "copy")
        return TraceGraph(nodes=[TraceNode("n0", op, {})], score=1.0)


def build_solver(name: str, task: ArcTask) -> Solver:
    if name in {"hybrid_symbolic", "hybrid_baseline"}:
        return HybridSymbolicSolver().fit(task)
    if name == "copy_input":
        return CopyInputSolver()
    if name == "nearest_neighbor_by_shape_histogram":
        return NearestNeighborSolver()
    if name == "most_common_train_output_shape_fill":
        return ModeFillSolver(task)
    if name == "consistent_color_map":
        return ColorMapSolver(task)
    if name == "crop_nonzero_bbox":
        return CropNonzeroSolver()
    raise ValueError(f"Unknown solver {name!r}")

