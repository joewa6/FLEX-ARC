from pathlib import Path

from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.hypothesis.plan5_solver import run_plan5_solver
from flex_arc.training.plan5_dataset import build_plan5_dataset
from flex_arc.training.plan5_training import train_plan5_prior
from flex_arc.utils.serialization import read_json, read_jsonl, write_jsonl


def _write_dataset(processed_root: Path) -> None:
    dataset_dir = processed_root / "synthetic_plan5b"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        ArcTask(
            task_id="recolor_a",
            dataset="synthetic_plan5b",
            split="train",
            train_pairs=[
                ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]]),
                ArcPair(input=[[0, 1], [1, 0]], output=[[0, 2], [2, 0]]),
            ],
            test_pairs=[ArcPair(input=[[1, 1], [0, 0]], output=[[2, 2], [0, 0]])],
        ),
        ArcTask(
            task_id="recolor_b",
            dataset="synthetic_plan5b",
            split="train",
            train_pairs=[
                ArcPair(input=[[3, 0], [0, 3]], output=[[4, 0], [0, 4]]),
                ArcPair(input=[[0, 3], [3, 0]], output=[[0, 4], [4, 0]]),
            ],
            test_pairs=[ArcPair(input=[[3, 3], [0, 0]], output=[[4, 4], [0, 0]])],
        ),
    ]
    write_jsonl(dataset_dir / "train.jsonl", [task.to_dict() for task in tasks])


def test_plan5b_builds_falsification_dataset(tmp_path: Path) -> None:
    processed_root = tmp_path / "processed"
    _write_dataset(processed_root)
    config = {
        "data": {"dataset": "synthetic_plan5b", "eval_split": "train", "processed_root": str(processed_root)},
        "model": {"max_candidate_parses": 4},
        "run": {"name": "test_plan5b"},
        "hypothesis": {
            "dataset_output_dir": str(tmp_path / "datasets"),
            "collect_candidate_budget": 10,
            "max_hypotheses": 10,
            "repair_budget": 1,
            "repair_probe_count": 2,
            "family_target_rows": 4,
            "template_cap_per_family": 2,
        },
    }
    dataset_path = build_plan5_dataset(config)
    rows = read_jsonl(dataset_path)
    summary = read_json(dataset_path.parent / "summary.json")
    assert rows
    assert "outcome_label" in rows[0]
    assert "repair_label" in rows[0]
    assert "task_family_hint" in rows[0]
    assert summary["tasks"] == 2
    assert summary["balance_summary"]["enabled"] is True
    assert summary["raw_rows"] >= summary["rows"]


def test_plan5b_trains_prior_model(tmp_path: Path) -> None:
    processed_root = tmp_path / "processed"
    _write_dataset(processed_root)
    dataset_config = {
        "data": {"dataset": "synthetic_plan5b", "eval_split": "train", "processed_root": str(processed_root)},
        "model": {"max_candidate_parses": 4},
        "run": {"name": "test_plan5b"},
        "hypothesis": {
            "dataset_output_dir": str(tmp_path / "datasets"),
            "collect_candidate_budget": 10,
            "max_hypotheses": 10,
            "repair_budget": 1,
            "repair_probe_count": 2,
            "family_target_rows": 4,
            "template_cap_per_family": 2,
        },
    }
    dataset_path = build_plan5_dataset(dataset_config)
    train_dir = train_plan5_prior(
        {
            "seed": 0,
            "hypothesis": {
                "dataset_path": str(dataset_path),
                "model_output_dir": str(tmp_path / "models"),
                "model_name": "test_plan5b_prior",
                "prior_hidden_dim": 32,
                "prior_depth": 1,
                "prior_dropout": 0.0,
                "dataset_validation_fraction": 0.5,
            },
            "train": {"epochs": 4, "lr": 0.005},
        }
    )
    assert (train_dir / "model.pt").exists()
    metrics = read_json(train_dir / "metrics.json")
    assert metrics["train_rows"] > 0
    assert (train_dir / "feature_spec.json").exists()
    assert metrics["mean_sample_weight_train"] > 0.0


def test_plan5b_solver_uses_prior_without_breaking_simple_solution(tmp_path: Path) -> None:
    processed_root = tmp_path / "processed"
    _write_dataset(processed_root)
    dataset_path = build_plan5_dataset(
        {
            "data": {"dataset": "synthetic_plan5b", "eval_split": "train", "processed_root": str(processed_root)},
            "model": {"max_candidate_parses": 4},
            "run": {"name": "test_plan5b"},
            "hypothesis": {
                "dataset_output_dir": str(tmp_path / "datasets"),
                "collect_candidate_budget": 10,
                "max_hypotheses": 10,
                "repair_budget": 1,
                "repair_probe_count": 2,
                "family_target_rows": 4,
                "template_cap_per_family": 2,
            },
        }
    )
    train_dir = train_plan5_prior(
        {
            "seed": 0,
            "hypothesis": {
                "dataset_path": str(dataset_path),
                "model_output_dir": str(tmp_path / "models"),
                "model_name": "test_plan5b_prior",
                "prior_hidden_dim": 32,
                "prior_depth": 1,
                "prior_dropout": 0.0,
                "dataset_validation_fraction": 0.5,
            },
            "train": {"epochs": 4, "lr": 0.005},
        }
    )
    task = ArcTask(
        task_id="recolor_eval",
        dataset="synthetic",
        split="train",
        train_pairs=[
            ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]]),
            ArcPair(input=[[0, 1], [1, 0]], output=[[0, 2], [2, 0]]),
        ],
        test_pairs=[ArcPair(input=[[1, 1], [0, 0]], output=[[2, 2], [0, 0]])],
    )
    artifacts = run_plan5_solver(
        task,
        {
            "model": {"max_candidate_parses": 4},
            "search": {"beam_width": 5, "max_steps": 40},
            "controller": {"repair_enabled": True},
            "hypothesis": {
                "max_hypotheses": 20,
                "repair_budget": 2,
                "use_learned_prior": True,
                "prior_model_path": str(train_dir / "model.pt"),
                "prior_prune_threshold": -1.0,
                "prior_junk_threshold": 2.0,
                "prior_rank_weight": 0.5,
                "prior_min_keep": 4,
            },
        },
    )
    assert artifacts.result.consistency is not None
    assert artifacts.result.consistency.exact_train_consistency == 1.0
    assert artifacts.result.explanation is not None
    assert artifacts.result.explanation.trace_id == "color_map"
    assert artifacts.prior_usage_rows
