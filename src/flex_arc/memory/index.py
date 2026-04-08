from __future__ import annotations

import numpy as np


def cosine_top_k(query: list[float], matrix: list[list[float]], top_k: int) -> list[tuple[int, float]]:
    if not matrix:
        return []
    q = np.array(query, dtype=float)
    out = []
    for idx, row in enumerate(matrix):
        v = np.array(row, dtype=float)
        denom = max(float(np.linalg.norm(q) * np.linalg.norm(v)), 1e-8)
        out.append((idx, float(np.dot(q, v) / denom)))
    return sorted(out, key=lambda item: item[1], reverse=True)[:top_k]

