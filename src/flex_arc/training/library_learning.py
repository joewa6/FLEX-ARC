from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from flex_arc.analysis.proposal_recall import run_proposal_recall_diagnostics
from flex_arc.evaluation.diagnostics import make_diagnostic_tasks
from flex_arc.library.recognition import (
    add_synthetic_recognition_examples,
    build_recognition_examples,
    mine_fragments_from_episode_paths,
    read_fragments,
    read_recognition_model,
    train_recognition_model,
    write_fragments,
    write_recognition_model,
)
from flex_arc.utils.logging import make_run_dir
from flex_arc.utils.serialization import write_json, write_jsonl


def _episode_paths(config: dict[str, Any]) -> list[Path]:
    cfg = config.get("library_learning", {})
    raw_paths = cfg.get("episode_paths", [])
    if isinstance(raw_paths, str):
        raw_paths = [item.strip() for item in raw_paths.split(",") if item.strip()]
    paths = [Path(path) for path in raw_paths]
    if paths:
        return paths
    memory_root = Path(cfg.get("memory_output_root", "outputs/memory"))
    return sorted(memory_root.glob("*/episodes/episodes.jsonl"))


def _recall_metrics(summary: dict[str, Any]) -> dict[str, float]:
    overall = summary.get("overall", {})
    return {
        "exact_candidate_rate": float(overall.get("exact_candidate_rate", 0.0)),
        "mean_best_train_consistency": float(overall.get("mean_best_train_consistency", 0.0)),
        "mean_candidate_count": float(overall.get("mean_candidate_count", 0.0)),
    }


def build_library_priors(config: dict[str, Any]) -> Path:
    cfg = config.get("library_learning", {})
    run_dir = make_run_dir(cfg.get("output_dir", "outputs/library_learning/runs"), cfg.get("name", "library_priors"))
    episode_paths = _episode_paths(config)
    fragments = mine_fragments_from_episode_paths(
        episode_paths,
        min_consistency=float(cfg.get("min_consistency", 0.25)),
        max_trace_len=int(cfg.get("max_trace_len", 6)),
        lift=bool(cfg.get("lift_fragments", True)),
    )
    fragments_path = run_dir / "fragments.jsonl"
    write_fragments(fragments_path, fragments)
    synthetic_tasks = make_diagnostic_tasks() if bool(cfg.get("include_synthetic", True)) else []
    examples = build_recognition_examples(
        fragments,
        dataset=config.get("data", {}).get("dataset", "arc_agi_1"),
        split=cfg.get("train_split", config.get("data", {}).get("eval_split", "train")),
        processed_root=config.get("data", {}).get("processed_root", "data/processed"),
        synthetic_tasks=synthetic_tasks,
    )
    if synthetic_tasks:
        examples = add_synthetic_recognition_examples(examples, synthetic_tasks)
    examples_path = run_dir / "recognition_examples.jsonl"
    write_jsonl(examples_path, [example.to_dict() for example in examples])
    recognizer = train_recognition_model(examples, fragments)
    recognizer_path = run_dir / "recognizer.json"
    write_recognition_model(recognizer_path, recognizer)
    write_json(
        run_dir / "summary.json",
        {
            "episode_paths": [str(path) for path in episode_paths],
            "fragment_count": len(fragments),
            "recognition_example_count": len(examples),
            "fragments_path": str(fragments_path),
            "recognizer_path": str(recognizer_path),
            "synthetic_example_count": len(synthetic_tasks),
        },
    )
    return run_dir


def gate_library_promotion(config: dict[str, Any]) -> Path:
    cfg = config.get("library_learning", {})
    run_dir = make_run_dir(cfg.get("promotion_output_dir", "outputs/library_learning/promotions"), cfg.get("promotion_name", "promotion_gate"))
    recognizer_path = Path(cfg["recognizer_path"])
    fragments_path = Path(cfg.get("fragments_path", recognizer_path.parent / "fragments.jsonl"))
    base_cfg = copy.deepcopy(config)
    base_cfg.setdefault("library", {})
    base_cfg["library"].pop("recognizer_path", None)
    after_cfg = copy.deepcopy(config)
    after_cfg.setdefault("library", {})
    after_cfg["library"]["recognizer_path"] = str(recognizer_path)
    split = cfg.get("validation_split", "validation")
    limit = cfg.get("validation_limit", 80)
    candidate_budget = cfg.get("candidate_budget", after_cfg.get("search", {}).get("max_steps", 80))
    before = run_proposal_recall_diagnostics(
        base_cfg,
        dataset=config.get("data", {}).get("dataset", "arc_agi_1"),
        split=split,
        processed_root=config.get("data", {}).get("processed_root", "data/processed"),
        limit=limit,
        output_dir=run_dir / "before",
        candidate_budget=candidate_budget,
        progress_every=int(cfg.get("progress_every", 25)),
    )
    after = run_proposal_recall_diagnostics(
        after_cfg,
        dataset=config.get("data", {}).get("dataset", "arc_agi_1"),
        split=split,
        processed_root=config.get("data", {}).get("processed_root", "data/processed"),
        limit=limit,
        output_dir=run_dir / "after",
        candidate_budget=candidate_budget,
        progress_every=int(cfg.get("progress_every", 25)),
    )
    before_metrics = _recall_metrics(before.summary)
    after_metrics = _recall_metrics(after.summary)
    min_recall_gain = float(cfg.get("min_exact_recall_gain", 0.0))
    min_consistency_gain = float(cfg.get("min_best_consistency_gain", 0.0))
    recall_delta = after_metrics["exact_candidate_rate"] - before_metrics["exact_candidate_rate"]
    consistency_delta = after_metrics["mean_best_train_consistency"] - before_metrics["mean_best_train_consistency"]
    accepted = (
        recall_delta >= min_recall_gain
        and consistency_delta >= min_consistency_gain
        and (recall_delta > 0.0 or consistency_delta > 0.0)
    )
    promoted_path = None
    if accepted and bool(cfg.get("write_promoted_library", False)):
        out_root = Path(cfg.get("promoted_library_root", "data/cache/library"))
        out_root.mkdir(parents=True, exist_ok=True)
        promoted_path = out_root / "fragments.jsonl"
        write_fragments(promoted_path, read_fragments(fragments_path))
        write_recognition_model(out_root / "recognizer.json", read_recognition_model(recognizer_path))
    write_json(
        run_dir / "promotion_summary.json",
        {
            "accepted": accepted,
            "recognizer_path": str(recognizer_path),
            "fragments_path": str(fragments_path),
            "promoted_path": str(promoted_path) if promoted_path else None,
            "before": before_metrics,
            "after": after_metrics,
            "delta": {key: after_metrics[key] - before_metrics[key] for key in before_metrics},
            "gates": {"min_exact_recall_gain": min_recall_gain, "min_best_consistency_gain": min_consistency_gain},
        },
    )
    return run_dir
