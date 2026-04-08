from __future__ import annotations

from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.library.recognition import (
    RecognitionExample,
    bias_schema_scores_with_recognizer,
    build_recognition_examples,
    mine_fragments_from_episode_paths,
    propose_library_fragments,
    task_feature_vector,
    train_recognition_model,
    write_fragments,
    write_recognition_model,
)
from flex_arc.memory.episode_store import EpisodeRecord, EpisodeStore
from flex_arc.schema.library import rank_schema_candidates
from flex_arc.traces.types import TraceGraph, TraceNode
from flex_arc.utils.serialization import write_jsonl


def _episode(task_id: str = "tile_task") -> EpisodeRecord:
    trace = TraceGraph([TraceNode("n0", "mask_tile_pattern", {"background": 0, "source_bbox": None})])
    return EpisodeRecord(
        task_id=task_id,
        dataset="unit",
        split="train",
        timestamp="2026-04-08T00:00:00+00:00",
        parse_id="p0",
        parse_signature={"object_count": 2},
        schema_id="pattern_fill",
        trace_id="candidate_mask_tile",
        trace_graph=trace,
        trace_fragments=["mask_tile_pattern"],
        score=1.0,
        score_breakdown={},
        solved=True,
        train_consistency=1.0,
        compactness=1.0,
        dead_copy=False,
        fallback=False,
        failure_tag=None,
        output_shape_mismatch=False,
    )


def test_mines_canonical_fragment_from_episode_store(tmp_path) -> None:
    store = EpisodeStore(tmp_path / "episodes.jsonl")
    store.add(_episode())
    store.save()

    fragments = mine_fragments_from_episode_paths([store.path])
    assert len(fragments) == 1
    assert fragments[0].family == "tile_like"
    assert "rotate_1" in fragments[0].lifted_views


def test_trains_recognizer_and_biases_schema_scores(tmp_path) -> None:
    task = ArcTask(
        "tile_task",
        "unit",
        "train",
        [ArcPair([[0, 7], [7, 0]], [[0, 0, 0, 7], [0, 0, 7, 0], [0, 7, 0, 0], [7, 0, 0, 0]])],
        [ArcPair([[0, 2], [2, 0]], [[0, 0, 0, 2], [0, 0, 2, 0], [0, 2, 0, 0], [2, 0, 0, 0]])],
    )
    processed = tmp_path / "processed" / "unit"
    write_jsonl(processed / "train.jsonl", [task.to_dict()])

    store = EpisodeStore(tmp_path / "episodes.jsonl")
    store.add(_episode())
    store.save()
    fragments = mine_fragments_from_episode_paths([store.path])
    examples = build_recognition_examples(fragments, dataset="unit", split="train", processed_root=tmp_path / "processed")
    model = train_recognition_model(examples, fragments)
    path = tmp_path / "recognizer.json"
    write_recognition_model(path, model)

    parse_summary = {"parse_id": "p0", "object_count": 2}
    base_scores = rank_schema_candidates(task, parse_summary, top_k=8)
    biased = bias_schema_scores_with_recognizer(task, base_scores, path, weight=1.0)
    assert biased[0][0].schema_id == "pattern_fill"
    features, names = task_feature_vector(task)
    assert len(features) == len(names)

    fragments_path = tmp_path / "fragments.jsonl"
    write_fragments(fragments_path, fragments)
    proposals = propose_library_fragments(task, parse_summary, biased, fragments_path=fragments_path, recognizer_path=path, top_k=3)
    assert proposals
    assert proposals[0].source == "library"
    assert proposals[0].metadata["fragment_family"] == "tile_like"
