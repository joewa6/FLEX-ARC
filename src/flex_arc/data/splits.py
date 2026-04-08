from __future__ import annotations

import random
from pathlib import Path


def deterministic_train_validation_split(
    files: list[Path],
    validation_fraction: float,
    seed: int,
) -> tuple[list[Path], list[Path]]:
    if not 0 <= validation_fraction < 1:
        raise ValueError("validation_fraction must be in [0, 1)")
    files = sorted(files)
    rng = random.Random(seed)
    shuffled = files[:]
    rng.shuffle(shuffled)
    n_val = int(round(len(shuffled) * validation_fraction))
    val = sorted(shuffled[:n_val])
    train = sorted(shuffled[n_val:])
    return train, val

