from __future__ import annotations

from typing import Any

from flex_arc.analysis.proposal_recall import classify_task_family
from flex_arc.augment.task_perspectives import generate_task_perspectives
from flex_arc.data.types import ArcTask
from flex_arc.hypothesis.pair_delta_encoder import encode_task_deltas, summarize_delta_set
from flex_arc.hypothesis.types import PairDeltaRecord
from flex_arc.teacher.types import TeacherRequest


def _grid_to_list(grid: Any) -> list[list[int]]:
    if grid is None:
        return []
    return [list(row) for row in grid]


def _serialize_pair_delta(delta: PairDeltaRecord) -> dict[str, Any]:
    return {
        "pair_index": delta.pair_index,
        "same_shape": delta.same_shape,
        "shape_delta": list(delta.shape_delta),
        "changed_fraction": float(delta.changed_fraction),
        "input_background": int(delta.input_background),
        "output_background": int(delta.output_background),
        "input_non_background_bbox": list(delta.input_non_background_bbox) if delta.input_non_background_bbox is not None else None,
        "output_non_background_bbox": list(delta.output_non_background_bbox) if delta.output_non_background_bbox is not None else None,
        "translation_hint": delta.translation_hint,
        "tile_hint": delta.tile_hint,
        "crop_hint": delta.crop_hint,
        "input_component_count": delta.input_component_count,
        "output_component_count": delta.output_component_count,
    }


def _output_shape_behavior_hint(deltas: list[PairDeltaRecord]) -> str:
    if not deltas:
        return "unknown"
    all_same = all(delta.same_shape for delta in deltas)
    if all_same:
        return "same_shape"
    all_crop = all(delta.crop_hint is not None and bool(delta.crop_hint.get("bbox_shape_matches_output")) for delta in deltas)
    if all_crop:
        return "crop_salient"
    return "changes_shape"


def build_teacher_request(
    task: ArcTask,
    deltas: list[PairDeltaRecord],
    config: dict[str, Any],
    candidate_budget: int | None = None,
) -> TeacherRequest:
    """
    Build a canonical TeacherRequest from a task and its shell-computed features.

    This is the single place that assembles the rich context the shell
    already knows (pair deltas, object summaries, family hints, perspective variants)
    into the form teachers consume.
    """
    hypothesis_cfg = config.get("hypothesis", {})
    budget = candidate_budget or int(hypothesis_cfg.get("teacher_candidate_budget", 128))
    allow_repairs = bool(hypothesis_cfg.get("allow_repairs", True))

    # Pair-level features
    pair_delta_rows = [_serialize_pair_delta(delta) for delta in deltas]

    # Family hints
    task_family_hint = classify_task_family(task)
    delta_summary = summarize_delta_set(deltas)
    if delta_summary.get("translation_fraction", 0.0) >= 0.5:
        weak_hint: str | None = "translate_like"
    elif delta_summary.get("tile_fraction", 0.0) >= 0.5:
        weak_hint = "tile_like"
    elif delta_summary.get("bbox_crop_fraction", 0.0) >= 0.5:
        weak_hint = "crop_like"
    else:
        weak_hint = None

    output_shape_hint = _output_shape_behavior_hint(deltas)

    # Train pairs serialized
    train_pairs_raw = [
        {"input": _grid_to_list(pair.input), "output": _grid_to_list(pair.output)}
        for pair in task.train_pairs
        if pair.output is not None
    ]

    # Test inputs
    test_inputs_raw = [_grid_to_list(pair.input) for pair in task.test_pairs]

    # Perspective variants (lightweight — no task execution here)
    generator_cfg = hypothesis_cfg.get("generator", {})
    perspective_cfg = generator_cfg.get("perspectives", {})
    perspectives: list[dict[str, Any]] = []
    if bool(perspective_cfg.get("enabled", False)):
        try:
            generated = generate_task_perspectives(task, perspective_cfg)
            for pv in generated:
                if pv.name == "identity":
                    continue
                perspectives.append({
                    "name": pv.name,
                    "transform": {"name": pv.transform.name, "params": pv.transform.params},
                    "inverse": {"name": pv.inverse.name, "params": pv.inverse.params},
                    "task": {
                        "task_id": pv.task.task_id,
                        "train_pairs": [
                            {"input": _grid_to_list(pair.input), "output": _grid_to_list(pair.output)}
                            for pair in pv.task.train_pairs
                            if pair.output is not None
                        ],
                        "test_inputs": [_grid_to_list(pair.input) for pair in pv.task.test_pairs],
                    },
                })
        except Exception:
            pass

    return TeacherRequest(
        task_id=task.task_id,
        dataset=task.dataset,
        split=task.split,
        train_pairs=train_pairs_raw,
        test_inputs=test_inputs_raw,
        pair_delta_rows=pair_delta_rows,
        object_summary={"parse_summary": {}, "scene_summary": {}},
        task_family_hint=task_family_hint,
        weak_family_hint=weak_hint,
        output_shape_behavior_hint=output_shape_hint,
        perspective_variants=perspectives,
        candidate_budget=budget,
        allow_repairs=allow_repairs,
    )
