from __future__ import annotations

from pathlib import Path

from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.hypothesis.hypothesis_proposer import propose_task_hypotheses
from flex_arc.hypothesis.pair_delta_encoder import encode_task_deltas
from flex_arc.training.plan5_dataset import build_plan5_dataset
from flex_arc.utils.serialization import read_json, read_jsonl, write_jsonl


def _task() -> ArcTask:
    return ArcTask(
        task_id="plan6_recolor",
        dataset="synthetic",
        split="train",
        train_pairs=[
            ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]]),
            ArcPair(input=[[0, 1], [1, 0]], output=[[0, 2], [2, 0]]),
        ],
        test_pairs=[ArcPair(input=[[1, 1], [0, 0]], output=[[2, 2], [0, 0]])],
    )


def test_plan6_generator_adds_perspective_lifted_candidates() -> None:
    task = _task()
    deltas = encode_task_deltas(task, max_candidate_parses=4)
    hypotheses = propose_task_hypotheses(
        task,
        deltas,
        {
            "model": {"max_candidate_parses": 4},
            "hypothesis": {
                "generator": {
                    "enabled": True,
                    "weak_family_enumerator": True,
                    "perspectives": {
                        "enabled": True,
                        "canonicalize_colors": True,
                        "dihedral": True,
                        "max_perspectives": 4,
                    },
                }
            },
        },
    )
    assert any(hypothesis.source_perspective != "identity" for hypothesis in hypotheses)
    assert any(hypothesis.source_generator.startswith("perspective_") for hypothesis in hypotheses)
    assert any(hypothesis.operator_graph.nodes[0].operator in {"rotate", "reflect", "color_map"} for hypothesis in hypotheses if hypothesis.source_perspective != "identity")


def test_plan6_dataset_includes_synthetic_tasks_and_generator_fields(tmp_path: Path) -> None:
    processed_root = tmp_path / "processed"
    dataset_dir = processed_root / "synthetic_plan6_local"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(dataset_dir / "train.jsonl", [_task().to_dict()])
    dataset_path = build_plan5_dataset(
        {
            "data": {"dataset": "synthetic_plan6_local", "eval_split": "train", "processed_root": str(processed_root)},
            "model": {"max_candidate_parses": 4},
            "run": {"name": "plan6_dataset_test"},
            "hypothesis": {
                "dataset_output_dir": str(tmp_path / "datasets"),
                "collect_candidate_budget": 20,
                "max_hypotheses": 20,
                "repair_budget": 1,
                "repair_probe_count": 2,
                "family_target_rows": 8,
                "template_cap_per_family": 4,
                "synthetic_task_limit": 2,
                "generator": {
                    "enabled": True,
                    "weak_family_enumerator": True,
                    "perspectives": {"enabled": True, "canonicalize_colors": True, "max_perspectives": 3},
                },
            },
        }
    )
    rows = read_jsonl(dataset_path)
    summary = read_json(dataset_path.parent / "summary.json")
    assert rows
    assert "source_generator" in rows[0]
    assert "source_perspective" in rows[0]
    assert "candidate_rank_before_falsification" in rows[0]
    assert summary["task_mix"]["synthetic_tasks"] == 2
    assert "weak_family_enumerator" in summary["generator_histogram"] or any(row["source_generator"] == "weak_family_enumerator" for row in rows)
