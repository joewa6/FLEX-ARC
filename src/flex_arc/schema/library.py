from __future__ import annotations

from flex_arc.data.types import ArcTask
from flex_arc.operators.execution import execute_trace
from flex_arc.schema.encoder import encode_task_family
from flex_arc.schema.retriever import retrieve_schemas
from flex_arc.schema.types import SchemaTemplate
from flex_arc.traces.types import TraceGraph, TraceNode


def _colors(grid: list[list[int]]) -> set[int]:
    return {value for row in grid for value in row}


def _trace_fits_any_pair(task: ArcTask, trace: TraceGraph) -> bool:
    return any(pair.output is not None and execute_trace(pair.input, trace) == pair.output for pair in task.train_pairs)


def _has_dihedral_evidence(task: ArcTask) -> bool:
    traces = [TraceGraph([TraceNode("n0", "reflect", {"axis": axis})]) for axis in ("horizontal", "vertical")]
    traces.extend(TraceGraph([TraceNode("n0", "rotate", {"k": k})]) for k in (1, 2, 3))
    return any(_trace_fits_any_pair(task, trace) for trace in traces)


def _has_palette_subset_evidence(task: ArcTask) -> bool:
    return any(pair.output is not None and _colors(pair.output) < _colors(pair.input) for pair in task.train_pairs)


def static_schema_library() -> list[SchemaTemplate]:
    prototypes = [
        ("identity", ["input_output_invariant"], ["copy"]),
        ("consistent_color_map", ["same_shape", "palette_transform"], ["color_map", "recolor"]),
        ("crop_nonzero_bbox", ["output_is_salient_bbox"], ["extract_nonzero_bbox"]),
        ("mode_fill", ["constant_output"], ["fill"]),
        ("nearest_neighbor_retrieval", ["example_reuse"], ["nearest_neighbor"]),
        ("object_recolor", ["same_shape", "object_palette_transform"], ["recolor"]),
        ("translate_like", ["same_shape", "object_motion"], ["translate"]),
        ("pattern_fill", ["integer_shape_multiple", "motif_repetition"], ["tile_pattern"]),
        ("reflect_rotate", ["same_shape", "dihedral_transform"], ["reflect", "rotate"]),
        ("object_delete", ["same_shape", "object_removal"], ["delete_color"]),
        ("object_isolate", ["same_shape", "object_extraction"], ["color_map"]),
    ]
    schemas: list[SchemaTemplate] = []
    for idx, (schema_id, invariants, motifs) in enumerate(prototypes):
        embedding = [0.0] * 12
        embedding[idx % len(embedding)] = 1.0
        schemas.append(SchemaTemplate(schema_id, embedding, invariants, motifs, {"source": "static"}))
    return schemas


def task_feature_flags(task: ArcTask) -> dict[str, bool]:
    same_shape = all(pair.output is not None and len(pair.input) == len(pair.output) and len(pair.input[0]) == len(pair.output[0]) for pair in task.train_pairs)
    identity = all(pair.input == pair.output for pair in task.train_pairs)
    constant_output = all(
        pair.output is not None
        and len(pair.output) * len(pair.output[0]) > 1
        and len({value for row in pair.output for value in row}) == 1
        for pair in task.train_pairs
    )
    cropped = any(pair.output is not None and (len(pair.output), len(pair.output[0])) != (len(pair.input), len(pair.input[0])) for pair in task.train_pairs)
    tiled = all(
        pair.output is not None
        and len(pair.output) % len(pair.input) == 0
        and len(pair.output[0]) % len(pair.input[0]) == 0
        for pair in task.train_pairs
    )
    return {
        "same_shape": same_shape,
        "identity": identity,
        "constant_output": constant_output,
        "cropped": cropped,
        "tiled": tiled,
    }


def schema_compatibility(task: ArcTask, schema: SchemaTemplate, parse_summary: dict | None = None) -> float:
    flags = task_feature_flags(task)
    sid = schema.schema_id
    score = 0.1
    if sid == "identity" and flags["identity"]:
        score += 1.0
    palette_preserving = all(pair.output is not None and _colors(pair.input) == _colors(pair.output) for pair in task.train_pairs)
    palette_changing = any(pair.output is not None and _colors(pair.input) != _colors(pair.output) for pair in task.train_pairs)
    if sid in {"consistent_color_map", "object_recolor"} and flags["same_shape"]:
        score += 0.7
    if sid == "translate_like" and flags["same_shape"] and palette_preserving:
        score += 1.0
    if sid == "translate_like" and flags["same_shape"] and not palette_preserving:
        score -= 0.2
    if sid in {"consistent_color_map", "object_recolor"} and flags["constant_output"] and not flags["identity"] and not flags["cropped"]:
        score -= 0.5
    if sid == "crop_nonzero_bbox" and flags["cropped"]:
        score += 0.8
    if sid == "mode_fill" and flags["constant_output"] and not flags["identity"]:
        score += 1.4
    if sid == "nearest_neighbor_retrieval":
        score += 0.2
    if sid == "pattern_fill" and flags["tiled"] and not flags["same_shape"]:
        score += 2.0
    if sid == "reflect_rotate" and flags["same_shape"] and not flags["identity"]:
        score += 1.4 if _has_dihedral_evidence(task) else 0.1
    if sid in {"object_delete", "object_isolate"} and flags["same_shape"] and not flags["identity"]:
        score += 0.9 if _has_palette_subset_evidence(task) else -0.2
    if sid == "object_recolor" and flags["same_shape"] and palette_changing:
        score += 0.5
    if parse_summary and sid in {"object_recolor", "translate_like"}:
        score += min(0.3, 0.05 * parse_summary.get("object_count", 0))
    return score


def rank_schema_candidates(
    task: ArcTask,
    parse_summary: dict | None = None,
    *,
    schema_enabled: bool = True,
    top_k: int = 5,
) -> list[tuple[SchemaTemplate, float]]:
    schemas = static_schema_library()
    if not schema_enabled:
        return [(schema, 0.0) for schema in schemas[:top_k]]
    query = encode_task_family(task)
    # Static prototype embeddings are intentionally coarse; compatibility is the useful early signal.
    retrieval = dict((schema.schema_id, score) for schema, score in retrieve_schemas(query, schemas, top_k=len(schemas)))
    scored = [
        (schema, schema_compatibility(task, schema, parse_summary) + 0.1 * retrieval.get(schema.schema_id, 0.0))
        for schema in schemas
    ]
    return sorted(scored, key=lambda item: item[1], reverse=True)[:top_k]
