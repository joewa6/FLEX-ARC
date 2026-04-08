from __future__ import annotations

from collections import Counter

from flex_arc.data.types import ArcTask


def encode_task_family(task: ArcTask) -> list[float]:
    colors = Counter()
    dims = []
    for pair in task.train_pairs:
        dims.extend([len(pair.input), len(pair.input[0])])
        for row in pair.input:
            colors.update(row)
    vector = [float(len(task.train_pairs)), float(sum(dims) / max(1, len(dims)))]
    vector.extend(float(colors.get(i, 0)) for i in range(10))
    return vector

