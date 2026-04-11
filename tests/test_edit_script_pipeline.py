from __future__ import annotations

from pathlib import Path

from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.edit_script.script_dataset import build_script_dataset
from flex_arc.edit_script.script_inference import TaskScriptHints, infer_task_script_hints
from flex_arc.edit_script.script_infer import infer_pair_script
from flex_arc.edit_script.script_training import train_script_model
from flex_arc.hypothesis.hypothesis_proposer import propose_task_hypotheses
from flex_arc.hypothesis.pair_delta_encoder import encode_task_deltas
from flex_arc.utils.serialization import read_json, read_jsonl, write_jsonl


def test_infer_pair_script_recolor() -> None:
    inference = infer_pair_script(
        "recolor_case",
        0,
        [[1, 0], [0, 1]],
        [[2, 0], [0, 2]],
        max_steps=2,
    )
    assert inference.exact
    assert inference.script_signature == "recolor"
    assert inference.next_edit == "recolor"


def test_infer_pair_script_two_step_crop_recolor() -> None:
    inference = infer_pair_script(
        "crop_recolor_case",
        0,
        [[0, 0, 0], [0, 3, 3], [0, 3, 3]],
        [[7, 7], [7, 7]],
        max_steps=2,
    )
    assert inference.exact
    assert inference.script_signature == "crop->recolor"


def test_build_script_dataset_and_train_model(tmp_path: Path) -> None:
    processed_root = tmp_path / "processed"
    dataset_dir = processed_root / "synthetic_plan7_local"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    task = ArcTask(
        task_id="local_recolor",
        dataset="synthetic_plan7_local",
        split="train",
        train_pairs=[
            ArcPair([[1, 0], [0, 1]], [[2, 0], [0, 2]]),
            ArcPair([[0, 1], [1, 0]], [[0, 2], [2, 0]]),
        ],
        test_pairs=[ArcPair([[1, 1], [0, 0]], [[2, 2], [0, 0]])],
    )
    write_jsonl(dataset_dir / "train.jsonl", [task.to_dict()])
    config = {
        "seed": 0,
        "data": {
            "dataset": "synthetic_plan7_local",
            "eval_split": "train",
            "processed_root": str(processed_root),
            "debug_limit": 1,
        },
        "script": {
            "name": "test_plan7_script",
            "model_name": "test_plan7_script",
            "dataset_output_dir": str(tmp_path / "script_datasets"),
            "model_output_dir": str(tmp_path / "script_models"),
            "include_real_pairs": True,
            "real_pair_require_exact": True,
            "synthetic_tasks_per_family": 2,
            "max_script_steps": 2,
            "validation_fraction": 0.2,
        },
    }
    dataset_path = build_script_dataset(config)
    rows = read_jsonl(dataset_path)
    summary = read_json(dataset_path.parent / "summary.json")
    assert rows
    assert summary["row_count"] == len(rows)
    assert "recolor" in summary["next_edit_histogram"]
    assert "second_edit_histogram" in summary
    assert "one_step_sufficient_histogram" in summary
    assert any("has_second_edit" in row for row in rows)
    assert any("one_step_sufficient" in row for row in rows)

    config["script"]["dataset_path"] = str(dataset_path)
    model_dir = train_script_model(config)
    metrics = read_json(model_dir / "metrics.json")
    predictions = read_jsonl(model_dir / "predictions.jsonl")
    assert (model_dir / "model.pkl").exists()
    assert metrics["train_rows"] > 0
    assert metrics["script_exact_match_train"] >= 0.5
    assert metrics["has_second_edit_accuracy_train"] >= 0.5
    assert metrics["one_step_sufficient_accuracy_train"] >= 0.5
    assert "first_edit_accuracy_validation" in metrics
    assert "one_step_sufficient_accuracy_validation" in metrics
    assert "preferred_order_accuracy_validation" in metrics
    assert isinstance(predictions, list)
    if predictions:
        assert "predicted_second_edit" in predictions[0]
        assert "predicted_has_second_edit" in predictions[0]
        assert "predicted_one_step_sufficient" in predictions[0]
        assert "predicted_preferred_order" in predictions[0]


def test_script_hints_bias_composition_candidates(tmp_path: Path) -> None:
    config = {
        "seed": 0,
        "script": {
            "name": "test_plan7_script_prior",
            "model_name": "test_plan7_script_prior",
            "dataset_output_dir": str(tmp_path / "script_datasets"),
            "model_output_dir": str(tmp_path / "script_models"),
            "include_real_pairs": False,
            "synthetic_tasks_per_family": 4,
            "max_script_steps": 2,
            "validation_fraction": 0.2,
        },
    }
    dataset_path = build_script_dataset(config)
    config["script"]["dataset_path"] = str(dataset_path)
    model_dir = train_script_model(config)

    task = ArcTask(
        task_id="crop_recolor_shell",
        dataset="synthetic",
        split="train",
        train_pairs=[
            ArcPair([[0, 0, 0], [0, 3, 3], [0, 3, 3]], [[7, 7], [7, 7]]),
            ArcPair([[0, 4, 0], [0, 4, 0], [0, 0, 0]], [[8], [8]]),
        ],
        test_pairs=[ArcPair([[0, 0, 0], [0, 5, 5], [0, 5, 5]], [[9, 9], [9, 9]])],
    )
    hints = infer_task_script_hints(task, model_dir / "model.pkl")
    assert hints.has_second_edit
    assert not hints.one_step_sufficient
    assert hints.first_edit == "crop"
    assert hints.preferred_order == "crop->recolor"

    deltas = encode_task_deltas(task)
    hypotheses = propose_task_hypotheses(
        task,
        deltas,
        {
            "model": {"max_candidate_parses": 4},
            "hypothesis": {
                "script_prior_enabled": True,
                "script_prior_model_path": str(model_dir / "model.pkl"),
                "script_prior_weight": 0.6,
                "generator": {"enabled": False},
            },
        },
    )
    assert hypotheses
    top = hypotheses[0]
    assert len(top.operator_graph.nodes) >= 2
    assert top.metadata.get("script_prior_bonus", 0.0) > 0.0


def test_order_sensitive_recolor_crop_hints(tmp_path: Path) -> None:
    config = {
        "seed": 0,
        "script": {
            "name": "test_plan7_order",
            "model_name": "test_plan7_order",
            "dataset_output_dir": str(tmp_path / "script_datasets"),
            "model_output_dir": str(tmp_path / "script_models"),
            "include_real_pairs": False,
            "synthetic_tasks_per_family": 4,
            "max_script_steps": 2,
            "validation_fraction": 0.2,
        },
    }
    dataset_path = build_script_dataset(config)
    config["script"]["dataset_path"] = str(dataset_path)
    model_dir = train_script_model(config)
    task = ArcTask(
        task_id="recolor_crop_shell",
        dataset="synthetic",
        split="train",
        train_pairs=[
            ArcPair([[0, 1, 0], [1, 5, 1], [0, 1, 0]], [[5]]),
            ArcPair([[0, 2, 0, 0], [2, 6, 6, 2], [0, 2, 0, 0]], [[6, 6]]),
        ],
        test_pairs=[ArcPair([[0, 3, 0], [3, 7, 0], [0, 0, 0]], [[7]])],
    )
    hints = infer_task_script_hints(task, model_dir / "model.pkl")
    assert hints.has_second_edit
    assert hints.preferred_order == "recolor->crop"


def test_script_hints_do_not_force_two_step_when_one_step_is_sufficient(monkeypatch) -> None:
    task = ArcTask(
        task_id="crop_shell_gate",
        dataset="synthetic",
        split="train",
        train_pairs=[
            ArcPair([[0, 0, 0], [0, 3, 3], [0, 3, 3]], [[3, 3], [3, 3]]),
            ArcPair([[0, 4, 0], [0, 4, 0], [0, 0, 0]], [[4], [4]]),
        ],
        test_pairs=[ArcPair([[0, 0, 0], [0, 5, 5], [0, 5, 5]], [[5, 5], [5, 5]])],
    )
    hints = TaskScriptHints(
        first_edit="crop",
        first_edit_confidence=0.95,
        second_edit="recolor",
        second_edit_confidence=0.78,
        has_second_edit=True,
        has_second_edit_confidence=0.67,
        one_step_sufficient=True,
        one_step_sufficient_confidence=0.88,
        preferred_order="crop->recolor",
        preferred_order_confidence=0.81,
        script_signature="crop->recolor",
        script_signature_confidence=0.69,
        pair_rows=[],
    )
    monkeypatch.setattr(
        "flex_arc.hypothesis.hypothesis_proposer.infer_task_script_hints",
        lambda *_args, **_kwargs: hints,
    )
    monkeypatch.setattr(
        "flex_arc.edit_script.script_inference.infer_task_script_hints",
        lambda *_args, **_kwargs: hints,
    )

    deltas = encode_task_deltas(task)
    hypotheses = propose_task_hypotheses(
        task,
        deltas,
        {
            "model": {"max_candidate_parses": 4},
            "hypothesis": {
                "script_prior_enabled": True,
                "script_prior_model_path": "unused.pkl",
                "script_prior_weight": 0.6,
                "generator": {"enabled": False},
            },
        },
    )
    assert hypotheses
    assert all(not item.trace_id.startswith("script_hint_") for item in hypotheses)
