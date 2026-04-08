from __future__ import annotations

import numpy as np

from flex_arc.schema.types import SchemaTemplate


def retrieve_schemas(query: list[float], schemas: list[SchemaTemplate], top_k: int = 5) -> list[tuple[SchemaTemplate, float]]:
    if not schemas:
        return []
    q = np.array(query, dtype=float)
    scored: list[tuple[SchemaTemplate, float]] = []
    for schema in schemas:
        v = np.array(schema.embedding, dtype=float)
        denom = max(float(np.linalg.norm(q) * np.linalg.norm(v)), 1e-8)
        scored.append((schema, float(np.dot(q, v) / denom)))
    return sorted(scored, key=lambda item: item[1], reverse=True)[:top_k]

