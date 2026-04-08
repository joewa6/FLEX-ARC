from __future__ import annotations

from flex_arc.perception.objects import ObjectWorld
from flex_arc.scene_graph.features import bbox_adjacent, bbox_alignment, bbox_contains
from flex_arc.scene_graph.types import SceneEdge, SceneGraph, SceneNode


def build_scene_graph(world: ObjectWorld) -> SceneGraph:
    nodes: list[SceneNode] = [
        SceneNode("background", "background", {"color": world.background_color}),
    ]
    for idx, obj in enumerate(world.objects):
        nodes.append(
            SceneNode(
                f"obj_{idx}",
                "object",
                {
                    "color": obj.color,
                    "bbox": obj.bbox,
                    "area": obj.area,
                    "centroid": obj.centroid,
                    "confidence": obj.confidence,
                    **obj.attrs,
                },
            )
        )
    edges: list[SceneEdge] = []
    for i, a in enumerate(world.objects):
        for j, b in enumerate(world.objects):
            if i == j:
                continue
            src, dst = f"obj_{i}", f"obj_{j}"
            if bbox_contains(a.bbox, b.bbox):
                edges.append(SceneEdge(src, dst, "contains", {}))
            if bbox_adjacent(a.bbox, b.bbox):
                edges.append(SceneEdge(src, dst, "adjacent", {}))
            alignment = bbox_alignment(a.bbox, b.bbox)
            if alignment:
                edges.append(SceneEdge(src, dst, "aligned", {"labels": alignment}))
            ar, ac = a.centroid
            br, bc = b.centroid
            edges.append(SceneEdge(src, dst, "relative_position", {"dr": br - ar, "dc": bc - ac}))
    return SceneGraph(nodes, edges, {"parse_id": world.parse_id, "source": world.source, "score": world.score})

