from __future__ import annotations

import random


def synthetic_grid(size: int = 8, colors: int = 4, seed: int | None = None) -> list[list[int]]:
    rng = random.Random(seed)
    return [[rng.randrange(colors) for _ in range(size)] for _ in range(size)]

