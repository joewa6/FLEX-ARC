from __future__ import annotations

from flex_arc.perception.objects import ObjectWorld


def rank_worlds(worlds: list[ObjectWorld]) -> list[ObjectWorld]:
    return sorted(worlds, key=lambda world: (world.score, len(world.objects)), reverse=True)

