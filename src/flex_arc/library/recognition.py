from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from math import sqrt
from pathlib import Path
from typing import Any

from flex_arc.data.loader import load_tasks
from flex_arc.data.types import ArcTask
from flex_arc.memory.episode_store import EpisodeRecord, EpisodeStore
from flex_arc.proposer.base import ProposedTrace
from flex_arc.schema.library import task_feature_flags
from flex_arc.traces.types import TraceGraph, TraceNode
from flex_arc.utils.serialization import read_json, read_jsonl, write_json, write_jsonl

FAMILY_ORDER = [
    "constant_fill_like",
    "crop_like",
    "delete_or_isolate_like",
    "recolor_like",
    "reflect_rotate_like",
    "tile_like",
    "translate_like",
    "unknown",
]


def _colors(grid: list[list[int]]) -> set[int]:
    return {value for row in grid for value in row}


def _shape(grid: list[list[int]]) -> tuple[int, int]:
    return len(grid), len(grid[0])


def _safe_mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def _trace_family(trace: TraceGraph) -> str:
    ops = {node.operator for node in trace.nodes}
    if ops <= {"copy"}:
        return "copy"
    if ops & {"recolor", "recolor_mask", "color_map"}:
        return "recolor_like"
    if ops & {"extract_nonzero_bbox", "crop_bbox", "crop_object_bbox"}:
        return "crop_like"
    if ops & {"translate", "translate_mask"}:
        return "translate_like"
    if ops & {"tile", "tile_pattern", "mask_tile_pattern"}:
        return "tile_like"
    if ops & {"reflect", "rotate"}:
        return "reflect_rotate_like"
    if ops & {"delete_color"}:
        return "delete_or_isolate_like"
    if ops & {"fill", "resize_fill"}:
        return "constant_fill_like"
    return "unknown"


def _classify_task_family(task: ArcTask) -> str:
    flags = task_feature_flags(task)
    if flags["identity"]:
        return "unknown"
    if flags["constant_output"]:
        return "constant_fill_like"
    if flags["tiled"] and not flags["same_shape"]:
        return "tile_like"
    if flags["cropped"]:
        return "crop_like"
    if flags["same_shape"]:
        input_colors = [_colors(pair.input) for pair in task.train_pairs]
        output_colors = [_colors(pair.output or pair.input) for pair in task.train_pairs]
        if any(out < inp for inp, out in zip(input_colors, output_colors)):
            return "delete_or_isolate_like"
        if any(inp != out for inp, out in zip(input_colors, output_colors)):
            return "recolor_like"
        if any(pair.output is not None and pair.input != pair.output for pair in task.train_pairs):
            return "translate_like"
    return "unknown"


def _operator_signature(trace: TraceGraph) -> str:
    return "->".join(node.operator for node in trace.nodes)


def _canonical_value(value: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return "INT"
    if isinstance(value, float):
        return "FLOAT"
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return [_canonical_value(item) for item in value]
    if isinstance(value, tuple):
        return [_canonical_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _canonical_value(val) for key, val in sorted(value.items(), key=lambda item: str(item[0]))}
    return str(value)


def canonical_trace_signature(trace: TraceGraph) -> str:
    nodes = [(node.operator, _canonical_value(node.params)) for node in trace.nodes]
    return repr(nodes)


@dataclass(frozen=True)
class FragmentRecord:
    fragment_id: str
    canonical_signature: str
    operator_signature: str
    family: str
    schema_ids: list[str]
    source_task_ids: list[str]
    trace_graph: TraceGraph
    usage_count: int
    solved_count: int
    mean_train_consistency: float
    lifted_views: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "FragmentRecord":
        trace = row["trace_graph"]
        return cls(
            fragment_id=row["fragment_id"],
            canonical_signature=row["canonical_signature"],
            operator_signature=row["operator_signature"],
            family=row["family"],
            schema_ids=list(row.get("schema_ids", [])),
            source_task_ids=list(row.get("source_task_ids", [])),
            trace_graph=TraceGraph(nodes=[TraceNode(**node) for node in trace.get("nodes", [])], edges=[], score=trace.get("score", 0.0), source_trace_ids=trace.get("source_trace_ids", [])),
            usage_count=int(row.get("usage_count", 0)),
            solved_count=int(row.get("solved_count", 0)),
            mean_train_consistency=float(row.get("mean_train_consistency", 0.0)),
            lifted_views=list(row.get("lifted_views", [])),
            metadata=row.get("metadata", {}),
        )


@dataclass(frozen=True)
class RecognitionExample:
    task_id: str
    dataset: str
    split: str
    family: str
    fragment_id: str
    schema_id: str
    train_consistency: float
    solved: bool
    features: list[float]
    feature_names: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RecognitionModel:
    feature_names: list[str]
    family_centroids: dict[str, list[float]]
    family_counts: dict[str, int]
    fragment_family: dict[str, str]
    fragment_scores: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "RecognitionModel":
        return cls(
            feature_names=list(row["feature_names"]),
            family_centroids={key: [float(v) for v in values] for key, values in row.get("family_centroids", {}).items()},
            family_counts={key: int(value) for key, value in row.get("family_counts", {}).items()},
            fragment_family={key: str(value) for key, value in row.get("fragment_family", {}).items()},
            fragment_scores={key: float(value) for key, value in row.get("fragment_scores", {}).items()},
            metadata=row.get("metadata", {}),
        )

    def predict_family_scores(self, features: list[float]) -> dict[str, float]:
        if not self.family_centroids:
            return {}
        scores: dict[str, float] = {}
        total = sum(self.family_counts.values()) or 1
        for family, centroid in self.family_centroids.items():
            distance = sqrt(sum((features[idx] - centroid[idx]) ** 2 for idx in range(min(len(features), len(centroid)))))
            prior = self.family_counts.get(family, 0) / total
            scores[family] = prior + 1.0 / (1.0 + distance)
        return scores


def task_feature_vector(task: ArcTask) -> tuple[list[float], list[str]]:
    train_count = len(task.train_pairs)
    in_heights = [len(pair.input) for pair in task.train_pairs]
    in_widths = [len(pair.input[0]) for pair in task.train_pairs]
    out_heights = [len(pair.output) for pair in task.train_pairs if pair.output is not None]
    out_widths = [len(pair.output[0]) for pair in task.train_pairs if pair.output is not None]
    same_shape = [float(pair.output is not None and _shape(pair.input) == _shape(pair.output)) for pair in task.train_pairs]
    palette_jaccard = []
    output_constant = []
    for pair in task.train_pairs:
        if pair.output is None:
            continue
        inp, out = _colors(pair.input), _colors(pair.output)
        palette_jaccard.append(len(inp & out) / max(1, len(inp | out)))
        output_constant.append(float(len(out) == 1 and len(pair.output) * len(pair.output[0]) > 1))
    family = _classify_task_family(task)
    family_onehot = [float(family == item) for item in FAMILY_ORDER]
    feature_names = [
        "train_count",
        "mean_input_height",
        "mean_input_width",
        "mean_output_height",
        "mean_output_width",
        "mean_output_input_height_ratio",
        "mean_output_input_width_ratio",
        "same_shape_rate",
        "mean_palette_jaccard",
        "constant_output_rate",
    ] + [f"family_hint_{item}" for item in FAMILY_ORDER]
    features = [
        float(train_count),
        _safe_mean([float(v) for v in in_heights]),
        _safe_mean([float(v) for v in in_widths]),
        _safe_mean([float(v) for v in out_heights]),
        _safe_mean([float(v) for v in out_widths]),
        _safe_mean([out_heights[idx] / max(1, in_heights[idx]) for idx in range(min(len(out_heights), len(in_heights)))]),
        _safe_mean([out_widths[idx] / max(1, in_widths[idx]) for idx in range(min(len(out_widths), len(in_widths)))]),
        _safe_mean(same_shape),
        _safe_mean(palette_jaccard),
        _safe_mean(output_constant),
    ] + family_onehot
    return features, feature_names


def mine_fragments_from_episode_paths(
    episode_paths: list[str | Path],
    *,
    min_consistency: float = 0.25,
    max_trace_len: int = 6,
    lift: bool = True,
) -> list[FragmentRecord]:
    grouped: dict[str, list[EpisodeRecord]] = defaultdict(list)
    for path in episode_paths:
        store = EpisodeStore(path)
        for record in store.all():
            if record.dead_copy or record.fallback:
                continue
            if record.train_consistency < min_consistency and not record.solved:
                continue
            if len(record.trace_graph.nodes) > max_trace_len:
                continue
            grouped[canonical_trace_signature(record.trace_graph)].append(record)
    fragments: list[FragmentRecord] = []
    for idx, (signature, records) in enumerate(sorted(grouped.items())):
        best = max(records, key=lambda record: (record.solved, record.train_consistency, -record.compactness))
        family = _trace_family(best.trace_graph)
        lifted_views = ["identity"]
        if lift:
            lifted_views.extend(["rotate_1", "rotate_2", "rotate_3", "reflect_horizontal", "reflect_vertical", "color_permutation"])
        fragments.append(
            FragmentRecord(
                fragment_id=f"fragment_{idx:05d}_{family}",
                canonical_signature=signature,
                operator_signature=_operator_signature(best.trace_graph),
                family=family,
                schema_ids=sorted({record.schema_id for record in records}),
                source_task_ids=sorted({record.task_id for record in records}),
                trace_graph=best.trace_graph,
                usage_count=len(records),
                solved_count=sum(1 for record in records if record.solved),
                mean_train_consistency=sum(record.train_consistency for record in records) / len(records),
                lifted_views=lifted_views,
                metadata={
                    "source": "episode_mining",
                    "best_task_id": best.task_id,
                    "best_trace_id": best.trace_id,
                    "max_train_consistency": max(record.train_consistency for record in records),
                },
            )
        )
    return fragments


def write_fragments(path: str | Path, fragments: list[FragmentRecord]) -> Path:
    write_jsonl(path, [fragment.to_dict() for fragment in fragments])
    return Path(path)


def read_fragments(path: str | Path) -> list[FragmentRecord]:
    return [FragmentRecord.from_dict(row) for row in read_jsonl(path)]


def build_recognition_examples(
    fragments: list[FragmentRecord],
    *,
    dataset: str = "arc_agi_1",
    split: str = "train",
    processed_root: str | Path = "data/processed",
    synthetic_tasks: list[ArcTask] | None = None,
) -> list[RecognitionExample]:
    task_map = {task.task_id: task for task in load_tasks(dataset, split, processed_root)}
    for task in synthetic_tasks or []:
        task_map[task.task_id] = task
    examples: list[RecognitionExample] = []
    for fragment in fragments:
        for task_id in fragment.source_task_ids:
            task = task_map.get(task_id)
            if task is None:
                continue
            features, feature_names = task_feature_vector(task)
            examples.append(
                RecognitionExample(
                    task_id=task.task_id,
                    dataset=task.dataset,
                    split=task.split,
                    family=fragment.family,
                    fragment_id=fragment.fragment_id,
                    schema_id=fragment.schema_ids[0] if fragment.schema_ids else "unknown",
                    train_consistency=fragment.mean_train_consistency,
                    solved=fragment.solved_count > 0,
                    features=features,
                    feature_names=feature_names,
                    metadata={"source": "mined_fragment"},
                )
            )
    return examples


def add_synthetic_recognition_examples(examples: list[RecognitionExample], tasks: list[ArcTask]) -> list[RecognitionExample]:
    out = list(examples)
    for task in tasks:
        features, feature_names = task_feature_vector(task)
        family = _classify_task_family(task)
        if family == "identity":
            family = "unknown"
        out.append(
            RecognitionExample(
                task_id=task.task_id,
                dataset=task.dataset,
                split=task.split,
                family=family,
                fragment_id=f"synthetic:{family}",
                schema_id=family,
                train_consistency=1.0,
                solved=True,
                features=features,
                feature_names=feature_names,
                metadata={"source": "synthetic"},
            )
        )
    return out


def train_recognition_model(examples: list[RecognitionExample], fragments: list[FragmentRecord]) -> RecognitionModel:
    if not examples:
        return RecognitionModel([], {}, {}, {}, {}, {"trained_examples": 0})
    feature_names = examples[0].feature_names
    grouped: dict[str, list[RecognitionExample]] = defaultdict(list)
    for example in examples:
        grouped[example.family].append(example)
    centroids = {}
    counts = {}
    for family, rows in grouped.items():
        counts[family] = len(rows)
        centroids[family] = [sum(row.features[idx] for row in rows) / len(rows) for idx in range(len(feature_names))]
    fragment_family = {fragment.fragment_id: fragment.family for fragment in fragments}
    fragment_scores = {
        fragment.fragment_id: fragment.mean_train_consistency + 0.1 * fragment.solved_count + 0.01 * fragment.usage_count
        for fragment in fragments
    }
    return RecognitionModel(feature_names, centroids, counts, fragment_family, fragment_scores, {"trained_examples": len(examples), "fragment_count": len(fragments)})


def write_recognition_model(path: str | Path, model: RecognitionModel) -> Path:
    write_json(path, model.to_dict())
    return Path(path)


def read_recognition_model(path: str | Path) -> RecognitionModel:
    return RecognitionModel.from_dict(read_json(path))


def bias_schema_scores_with_recognizer(
    task: ArcTask,
    schema_scores: list[tuple[Any, float]],
    recognizer_path: str | Path | None,
    *,
    weight: float = 0.25,
) -> list[tuple[Any, float]]:
    if not recognizer_path:
        return schema_scores
    path = Path(recognizer_path)
    if not path.exists():
        return schema_scores
    model = read_recognition_model(path)
    features, _names = task_feature_vector(task)
    family_scores = model.predict_family_scores(features)
    schema_to_family = {
        "mode_fill": "constant_fill_like",
        "crop_nonzero_bbox": "crop_like",
        "object_delete": "delete_or_isolate_like",
        "object_isolate": "delete_or_isolate_like",
        "consistent_color_map": "recolor_like",
        "object_recolor": "recolor_like",
        "reflect_rotate": "reflect_rotate_like",
        "pattern_fill": "tile_like",
        "translate_like": "translate_like",
    }
    return sorted(
        (
            (schema, score + weight * family_scores.get(schema_to_family.get(schema.schema_id, "unknown"), 0.0))
            for schema, score in schema_scores
        ),
        key=lambda item: item[1],
        reverse=True,
    )


def propose_library_fragments(
    task: ArcTask,
    parse_summary: dict[str, Any],
    schema_scores: list[tuple[Any, float]],
    *,
    fragments_path: str | Path | None = None,
    recognizer_path: str | Path | None = None,
    top_k: int = 8,
) -> list[ProposedTrace]:
    if not fragments_path:
        return []
    path = Path(fragments_path)
    if not path.exists():
        return []
    fragments = read_fragments(path)
    if not fragments:
        return []
    family_scores: dict[str, float] = {}
    if recognizer_path and Path(recognizer_path).exists():
        model = read_recognition_model(recognizer_path)
        features, _names = task_feature_vector(task)
        family_scores = model.predict_family_scores(features)
    top_families = {
        family for family, _score in sorted(family_scores.items(), key=lambda item: item[1], reverse=True)[:2]
    }
    schema_to_family = {
        "mode_fill": "constant_fill_like",
        "crop_nonzero_bbox": "crop_like",
        "object_delete": "delete_or_isolate_like",
        "object_isolate": "delete_or_isolate_like",
        "consistent_color_map": "recolor_like",
        "object_recolor": "recolor_like",
        "reflect_rotate": "reflect_rotate_like",
        "pattern_fill": "tile_like",
        "translate_like": "translate_like",
    }
    hinted_families = {schema_to_family.get(schema.schema_id, "unknown") for schema, _score in schema_scores[:3]}
    task_family = _classify_task_family(task)
    schema_score_by_id = {schema.schema_id: score for schema, score in schema_scores}
    ranked = []
    for fragment in fragments:
        if task_family != "unknown" and fragment.family != task_family:
            continue
        if top_families and fragment.family not in top_families:
            continue
        if not top_families and fragment.family not in hinted_families:
            continue
        schema_score = max([schema_score_by_id.get(schema_id, 0.0) for schema_id in fragment.schema_ids] or [0.0])
        score = family_scores.get(fragment.family, 0.0) + 0.1 * fragment.mean_train_consistency + 0.01 * fragment.usage_count + 0.05 * schema_score
        ranked.append((fragment, score))
    out: list[ProposedTrace] = []
    for fragment, score in sorted(ranked, key=lambda item: item[1], reverse=True)[:top_k]:
        schema_id = fragment.schema_ids[0] if fragment.schema_ids else "library_fragment"
        out.append(
            ProposedTrace(
                candidate_id=f"{task.task_id}:{parse_summary['parse_id']}:library:{fragment.fragment_id}",
                parse_id=parse_summary["parse_id"],
                schema_id=schema_id,
                trace_graph=fragment.trace_graph,
                source="library",
                proposal_score=score,
                metadata={
                    "trace_id": f"library_{fragment.fragment_id}",
                    "fragment_id": fragment.fragment_id,
                    "fragment_family": fragment.family,
                    "operator_signature": fragment.operator_signature,
                    "library_mean_train_consistency": fragment.mean_train_consistency,
                    "library_usage_count": fragment.usage_count,
                },
            )
        )
    return out
