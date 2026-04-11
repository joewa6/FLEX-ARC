from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any


def binary_calibration_rows(
    probabilities: list[float],
    labels: list[int],
    *,
    bins: int = 10,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not probabilities:
        return rows
    bucketed: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for prob, label in zip(probabilities, labels):
        idx = min(bins - 1, max(0, int(prob * bins)))
        bucketed[idx].append((prob, label))
    for idx in range(bins):
        items = bucketed.get(idx, [])
        if not items:
            continue
        rows.append(
            {
                "bin": idx,
                "count": len(items),
                "mean_probability": sum(prob for prob, _ in items) / len(items),
                "empirical_rate": sum(label for _, label in items) / len(items),
            }
        )
    return rows


def multiclass_accuracy(predicted: list[int], truth: list[int]) -> float:
    if not truth:
        return 0.0
    return sum(int(p == t) for p, t in zip(predicted, truth)) / len(truth)


def label_histogram(values: list[str]) -> dict[str, int]:
    return dict(Counter(values))
