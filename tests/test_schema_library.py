from __future__ import annotations

from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.schema.library import rank_schema_candidates


def test_schema_library_ranks_color_map_for_same_shape_transform() -> None:
    task = ArcTask("cmap", "unit", "train", [ArcPair([[1]], [[2]])], [ArcPair([[1]], [[2]])])
    ranked = rank_schema_candidates(task, {"object_count": 1}, top_k=3)
    ids = [schema.schema_id for schema, _ in ranked]
    assert "consistent_color_map" in ids


def test_schema_disabled_uses_neutral_scores() -> None:
    task = ArcTask("copy", "unit", "train", [ArcPair([[1]], [[1]])], [ArcPair([[1]], [[1]])])
    ranked = rank_schema_candidates(task, schema_enabled=False, top_k=2)
    assert [score for _, score in ranked] == [0.0, 0.0]

