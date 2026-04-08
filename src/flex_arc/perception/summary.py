from __future__ import annotations

from flex_arc.perception.objects import ObjectWorld
from flex_arc.scene_graph.builder import build_scene_graph


def summarize_world(task_id: str, world: ObjectWorld, *, pair_index: int = 0) -> dict:
    graph = build_scene_graph(world)
    colors = sorted({obj.color for obj in world.objects if obj.color is not None})
    areas = [obj.area for obj in world.objects]
    bbox_areas = [(obj.bbox[2] - obj.bbox[0]) * (obj.bbox[3] - obj.bbox[1]) for obj in world.objects]
    return {
        "task_id": task_id,
        "pair_index": pair_index,
        "parse_id": world.parse_id,
        "parse_source": world.source,
        "parse_score": world.score,
        "object_count": len(world.objects),
        "background_color": world.background_color,
        "color_set": colors,
        "avg_object_area": sum(areas) / max(1, len(areas)),
        "max_bbox_area": max(bbox_areas) if bbox_areas else 0,
        "graph_nodes": len(graph.nodes),
        "graph_edges": len(graph.edges),
    }


def summarize_worlds(task_id: str, worlds: list[ObjectWorld], *, pair_index: int = 0) -> list[dict]:
    return [summarize_world(task_id, world, pair_index=pair_index) for world in worlds]
