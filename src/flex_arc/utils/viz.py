from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

Grid = list[list[int]]


def save_grid_png(grid: Grid, path: str | Path, *, title: str | None = None) -> None:
    arr = np.array(grid, dtype=int)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(max(2, arr.shape[1] / 3), max(2, arr.shape[0] / 3)))
    plt.imshow(arr, vmin=0, vmax=9, cmap="tab10")
    plt.xticks([])
    plt.yticks([])
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

