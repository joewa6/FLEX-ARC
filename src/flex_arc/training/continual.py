from __future__ import annotations

import copy
import datetime as dt
import random
import signal
from contextlib import contextmanager
from collections import Counter
from pathlib import Path
from typing import Any

from flex_arc.data.loader import load_tasks
from flex_arc.data.types import ArcTask
from flex_arc.evaluation.evaluator import run_evaluation
from flex_arc.memory.episode_store import EpisodeRecord, EpisodeStore
from flex_arc.memory.schema_stats import SchemaStatsStore
from flex_arc.memory.store import ReasoningMemory
from flex_arc.memory.trace_fragments import TraceFragmentStore
from flex_arc.memory.write_gate import WriteGateConfig, score_episode, should_write_episode
from flex_arc.schema.types import SchemaTemplate
from flex_arc.search.baseline_plus import run_baseline_plus_search
from flex_arc.search.proposer_search import run_baseline_plus_proposer_search
from flex_arc.utils.logging import make_run_dir
from flex_arc.utils.serialization import read_json, write_json, write_jsonl


class EpisodeTimeoutError(TimeoutError):
    pass


@contextmanager
def _episode_timeout(seconds: int | None):
    if seconds is None or seconds <= 0:
        yield
        return

    def _handle_timeout(signum, frame):  # pragma: no cover - signal path is integration-tested.
        raise EpisodeTimeoutError(f"Episode exceeded {seconds} seconds")

    old_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _handle_timeout)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


def _task_solved(task: ArcTask, predictions: list[list[list[int]]]) -> bool:
    if len(predictions) != len(task.test_pairs):
        return False
    return all(pair.output is not None and predictions[idx] == pair.output for idx, pair in enumerate(task.test_pairs))


def _episode_from_search(task: ArcTask, artifacts, *, attempt: int, run_id: str) -> EpisodeRecord:
    explanation = artifacts.result.explanation
    consistency = artifacts.result.consistency
    if explanation is None or consistency is None:
        raise RuntimeError(f"No explanation for task {task.task_id}")
    parse_signature = dict(explanation.metadata.get("parse_summary", {}))
    solved = _task_solved(task, explanation.test_predictions)
    dead_copy = explanation.trace_id == "copy" and consistency.exact_train_consistency < 1.0
    fallback = "fallback" in explanation.trace_id
    provisional = EpisodeRecord(
        task_id=task.task_id,
        dataset=task.dataset,
        split=task.split,
        timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
        parse_id=explanation.parse_id,
        parse_signature=parse_signature,
        schema_id=explanation.schema_id,
        trace_id=explanation.trace_id,
        trace_graph=explanation.trace,
        trace_fragments=[node.operator for node in explanation.trace.nodes],
        score=0.0,
        score_breakdown={},
        solved=solved,
        train_consistency=consistency.exact_train_consistency,
        compactness=consistency.compactness,
        dead_copy=dead_copy,
        fallback=fallback,
        failure_tag=consistency.failure_reason,
        output_shape_mismatch=consistency.failure_reason == "output_shape_mismatch",
        metadata={
            "attempt": attempt,
            "run_id": run_id,
            "candidate_id": explanation.candidate_id,
            "stopped_reason": artifacts.result.stopped_reason,
            "search_steps": artifacts.result.steps,
            "trace_prior_score": explanation.metadata.get("trace_prior_score", 0.0),
            "schema_score": explanation.metadata.get("schema_score", 0.0),
        },
    )
    score, breakdown = score_episode(provisional)
    return EpisodeRecord(
        task_id=provisional.task_id,
        dataset=provisional.dataset,
        split=provisional.split,
        timestamp=provisional.timestamp,
        parse_id=provisional.parse_id,
        parse_signature=provisional.parse_signature,
        schema_id=provisional.schema_id,
        trace_id=provisional.trace_id,
        trace_graph=provisional.trace_graph,
        trace_fragments=provisional.trace_fragments,
        score=score,
        score_breakdown=breakdown,
        solved=provisional.solved,
        train_consistency=provisional.train_consistency,
        compactness=provisional.compactness,
        dead_copy=provisional.dead_copy,
        fallback=provisional.fallback,
        failure_tag=provisional.failure_tag,
        output_shape_mismatch=provisional.output_shape_mismatch,
        metadata=provisional.metadata,
    )


def _sample_task(
    rng: random.Random,
    tasks_by_id: dict[str, ArcTask],
    pools: dict[str, set[str]],
) -> ArcTask:
    weights = [("unsolved", 0.7), ("recently_improved", 0.2), ("solved", 0.1)]
    available = [(name, weight) for name, weight in weights if pools[name]]
    if not available:
        return tasks_by_id[rng.choice(sorted(tasks_by_id))]
    total = sum(weight for _, weight in available)
    threshold = rng.random() * total
    cumulative = 0.0
    for name, weight in available:
        cumulative += weight
        if threshold <= cumulative:
            return tasks_by_id[rng.choice(sorted(pools[name]))]
    return tasks_by_id[rng.choice(sorted(pools[available[-1][0]]))]


def _attempt_config(base_cfg: dict[str, Any], attempt: int) -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    cfg.setdefault("model", {})
    cfg.setdefault("search", {})
    cfg.setdefault("memory", {})
    cfg["memory"]["updates_enabled"] = False
    max_parses = max(1, int(cfg["model"].get("max_candidate_parses", 4)))
    retrieval_top_k = max(1, int(cfg["search"].get("retrieval_top_k", 5)))
    cfg["model"]["max_candidate_parses"] = min(max_parses + attempt % 3, 8)
    cfg["search"]["retrieval_top_k"] = min(retrieval_top_k + attempt % 2, 8)
    cfg["search"]["candidate_order_seed"] = int(cfg.get("seed", 0)) + attempt
    return cfg


def _run_search(task: ArcTask, config: dict[str, Any]):
    if config.get("model", {}).get("solver") == "baseline_plus_proposer":
        return run_baseline_plus_proposer_search(task, config)
    return run_baseline_plus_search(task, config)


def _write_reasoning_memory(record: EpisodeRecord, cfg: dict[str, Any]) -> None:
    memory_cfg = cfg.get("memory", {})
    root = memory_cfg.get("root", "data/cache/memory")
    memory = ReasoningMemory(root)
    memory.traces.add(f"{record.dataset}:{record.task_id}:{record.trace_id}", record.trace_graph, trace_embedding_from_record(record))
    memory.schemas.add(
        SchemaTemplate(
            schema_id=f"{record.schema_id}:{record.task_id}",
            embedding=encode_task_family_stub(record),
            invariants=[],
            operator_motifs=list(record.trace_fragments),
            metadata={
                "source_task": record.task_id,
                "dataset": record.dataset,
                "train_consistency": record.train_consistency,
                "solved": record.solved,
                "updated_at": record.timestamp,
                "base_schema_id": record.schema_id,
            },
        )
    )
    memory.save()


def encode_task_family_stub(record: EpisodeRecord) -> list[float]:
    return [
        float(record.train_consistency),
        float(record.solved),
        float(record.dead_copy),
        float(record.fallback),
        float(record.compactness),
        float(len(record.trace_fragments)),
        float(record.output_shape_mismatch),
        float(record.parse_signature.get("object_count", 0) or 0),
        float(record.parse_signature.get("graph_nodes", 0) or 0),
        float(record.parse_signature.get("graph_edges", 0) or 0),
        0.0,
        0.0,
    ]


def trace_embedding_from_record(record: EpisodeRecord) -> list[float]:
    counts = Counter(record.trace_fragments)
    return [
        1.0,
        float(len(record.trace_fragments)),
        float(counts.get("copy", 0)),
        float(counts.get("color_map", 0)),
        float(counts.get("extract_nonzero_bbox", 0)),
        float(counts.get("resize_fill", 0)),
        float(counts.get("translate", 0)),
        float(counts.get("recolor_mask", 0)),
        float(counts.get("translate_mask", 0)),
        float(counts.get("crop_object_bbox", 0)),
        float(counts.get("tile_pattern", 0)),
    ]


def _write_checkpoint(run_dir: Path, cfg: dict[str, Any], checkpoint_idx: int) -> Path:
    eval_cfg = copy.deepcopy(cfg)
    eval_cfg.setdefault("data", {})
    eval_cfg.setdefault("memory", {})
    eval_cfg["memory"]["updates_enabled"] = False
    eval_cfg["data"]["eval_split"] = eval_cfg.get("continual", {}).get("checkpoint_split", "validation")
    eval_cfg["data"]["debug_limit"] = eval_cfg.get("continual", {}).get("checkpoint_limit")
    eval_cfg.setdefault("run", {})
    eval_cfg["run"]["output_dir"] = str(run_dir / "checkpoints")
    eval_cfg["run"]["name"] = f"checkpoint_{checkpoint_idx:04d}"
    return run_evaluation(eval_cfg)


def _write_continual_artifacts(
    run_dir: Path,
    *,
    episode_store: EpisodeStore,
    schema_stats: SchemaStatsStore,
    fragments: TraceFragmentStore,
    rows: list[dict[str, Any]],
    checkpoint_rows: list[dict[str, Any]],
    attempts: int,
) -> None:
    episode_store.save()
    schema_stats.save()
    fragments.save()
    write_jsonl(run_dir / "episodes.jsonl", rows)
    write_jsonl(run_dir / "checkpoints.jsonl", checkpoint_rows)
    write_json(
        run_dir / "summary.json",
        {
            "episodes": len(rows),
            "attempts_per_task": attempts,
            "accepted_writes": sum(1 for row in rows if row["accepted"]),
            "solved_writes": sum(1 for row in rows if row["accepted"] and row["solved"]),
            "dead_copy_rate": sum(1 for row in rows if row["dead_copy"]) / max(1, len(rows)),
            "fallback_rate": sum(1 for row in rows if row["fallback"]) / max(1, len(rows)),
            "checkpoints": checkpoint_rows,
            "schema_stats_path": str(schema_stats.path),
            "trace_fragments_path": str(fragments.path),
            "episode_store_path": str(episode_store.path),
        },
    )


def _should_rollback_checkpoint(
    previous_metrics: dict[str, Any] | None,
    current_metrics: dict[str, Any],
    continual_cfg: dict[str, Any],
) -> tuple[bool, str]:
    if previous_metrics is None:
        return False, "first_checkpoint"
    solve_drop = float(previous_metrics.get("exact_task_solve_rate", 0.0)) - float(current_metrics.get("exact_task_solve_rate", 0.0))
    dead_copy_rise = float(current_metrics.get("dead_copy_trace_rate", 0.0)) - float(previous_metrics.get("dead_copy_trace_rate", 0.0))
    fallback_rise = float(current_metrics.get("fallback_trace_rate", 0.0)) - float(previous_metrics.get("fallback_trace_rate", 0.0))
    consistency_gain = float(current_metrics.get("exact_train_pair_consistency_rate", 0.0)) - float(previous_metrics.get("exact_train_pair_consistency_rate", 0.0))
    if solve_drop > float(continual_cfg.get("rollback_solve_drop_threshold", 0.01)):
        return True, "solve_rate_drop"
    if dead_copy_rise > float(continual_cfg.get("rollback_dead_copy_rise_threshold", 0.03)):
        return True, "dead_copy_rate_rise"
    if fallback_rise > float(continual_cfg.get("rollback_fallback_rise_threshold", 0.03)) and consistency_gain <= 0.0:
        return True, "fallback_rate_rise_without_consistency_gain"
    return False, "kept"


def run_continual_prior_build(config: dict[str, Any]) -> Path:
    continual_cfg = config.get("continual", {})
    data_cfg = config.get("data", {})
    memory_policy = config.get("memory_policy", {})
    seed = int(config.get("seed", 0))
    rng = random.Random(seed)
    run_dir = make_run_dir(continual_cfg.get("output_dir", "outputs/continual/runs"), continual_cfg.get("name", "prior_build"))
    train_split = continual_cfg.get("train_split", data_cfg.get("eval_split", "train"))
    tasks = load_tasks(
        data_cfg.get("dataset", "arc_agi_1"),
        train_split,
        data_cfg.get("processed_root", "data/processed"),
        limit=continual_cfg.get("task_limit", data_cfg.get("debug_limit")),
    )
    tasks_by_id = {task.task_id: task for task in tasks}
    pools = {"unsolved": set(tasks_by_id), "recently_improved": set(), "solved": set()}
    store_root = Path(continual_cfg.get("memory_output_root", "outputs/memory"))
    episode_store = EpisodeStore(store_root / "episodes" / "episodes.jsonl")
    schema_stats = SchemaStatsStore(store_root / "schema_stats" / "schema_stats.jsonl")
    fragments = TraceFragmentStore(store_root / "trace_fragments" / "trace_fragments.jsonl")
    gate_cfg = WriteGateConfig(
        min_consistency=float(memory_policy.get("min_consistency", 0.25)),
        margin=float(memory_policy.get("margin", 0.05)),
        delta_consistency=float(memory_policy.get("delta_consistency", 0.1)),
        max_trace_len=int(memory_policy.get("max_trace_len", 6)),
        poor_compactness=float(memory_policy.get("poor_compactness", 6.0)),
        frozen_splits=tuple(memory_policy.get("frozen_splits", ["validation", "train_checkpoint_val", "public_evaluation"])),
        allow_unsolved_nonfallback=bool(memory_policy.get("allow_unsolved_nonfallback", True)),
    )

    episodes = int(continual_cfg.get("episodes", 25))
    attempts = int(continual_cfg.get("attempts_per_task", 12))
    checkpoint_every = int(continual_cfg.get("checkpoint_every", 25))
    write_reasoning_memory = bool(continual_cfg.get("write_reasoning_memory", True))
    progress_every = int(continual_cfg.get("progress_every", 5))
    episode_timeout_sec = int(continual_cfg.get("episode_timeout_sec", 0) or 0)
    log_episode_start = bool(continual_cfg.get("log_episode_start", False))
    rows: list[dict[str, Any]] = []
    checkpoint_rows: list[dict[str, Any]] = []
    best_by_task = episode_store.best_by_task()
    accepted_batch: list[EpisodeRecord] = []
    previous_checkpoint_metrics: dict[str, Any] | None = None

    for episode_idx in range(1, episodes + 1):
        task = _sample_task(rng, tasks_by_id, pools)
        attempt_records: list[EpisodeRecord] = []
        if log_episode_start:
            print(
                (
                    f"[continual] begin episode={episode_idx}/{episodes} task={task.task_id} "
                    f"attempts={attempts} timeout_sec={episode_timeout_sec}"
                ),
                flush=True,
            )
        try:
            with _episode_timeout(episode_timeout_sec):
                for attempt in range(attempts):
                    artifacts = _run_search(task, _attempt_config(config, attempt))
                    attempt_records.append(_episode_from_search(task, artifacts, attempt=attempt, run_id=run_dir.name))
        except EpisodeTimeoutError:
            pools["recently_improved"].discard(task.task_id)
            if task.task_id not in pools["solved"]:
                pools["unsolved"].add(task.task_id)
            rows.append(
                {
                    "episode": episode_idx,
                    "task_id": task.task_id,
                    "attempts": len(attempt_records),
                    "accepted": False,
                    "decision_reason": "episode_timeout",
                    "score": 0.0,
                    "solved": False,
                    "train_consistency": 0.0,
                    "schema_id": "timeout",
                    "trace_id": "timeout",
                    "dead_copy": False,
                    "fallback": False,
                    "failure_tag": "episode_timeout",
                }
            )
            print(
                (
                    f"[continual] episode={episode_idx}/{episodes} task={task.task_id} "
                    f"accepted=False reason=episode_timeout attempts_completed={len(attempt_records)} "
                    f"timeout_sec={episode_timeout_sec}"
                ),
                flush=True,
            )
            _write_continual_artifacts(
                run_dir,
                episode_store=episode_store,
                schema_stats=schema_stats,
                fragments=fragments,
                rows=rows,
                checkpoint_rows=checkpoint_rows,
                attempts=attempts,
            )
            continue
        best = max(attempt_records, key=lambda record: record.score)
        decision = should_write_episode(best, previous_best=best_by_task.get(task.task_id), config=gate_cfg)
        if decision.accepted:
            episode_store.add(best)
            schema_stats.update(best)
            fragments.update(best)
            best_by_task[task.task_id] = best
            accepted_batch.append(best)
            if write_reasoning_memory:
                _write_reasoning_memory(best, config)
            pools["unsolved"].discard(task.task_id)
            pools["recently_improved"].add(task.task_id)
            if best.solved:
                pools["recently_improved"].discard(task.task_id)
                pools["solved"].add(task.task_id)
        else:
            pools["recently_improved"].discard(task.task_id)
            if task.task_id not in pools["solved"]:
                pools["unsolved"].add(task.task_id)
        rows.append(
            {
                "episode": episode_idx,
                "task_id": task.task_id,
                "attempts": attempts,
                "accepted": decision.accepted,
                "decision_reason": decision.reason,
                "score": best.score,
                "solved": best.solved,
                "train_consistency": best.train_consistency,
                "schema_id": best.schema_id,
                "trace_id": best.trace_id,
                "dead_copy": best.dead_copy,
                "fallback": best.fallback,
                "failure_tag": best.failure_tag,
            }
        )
        if progress_every and (episode_idx == 1 or episode_idx % progress_every == 0):
            print(
                (
                    f"[continual] episode={episode_idx}/{episodes} task={task.task_id} "
                    f"accepted={decision.accepted} reason={decision.reason} "
                    f"score={best.score:.3f} consistency={best.train_consistency:.3f} "
                    f"schema={best.schema_id} trace={best.trace_id}"
                ),
                flush=True,
            )
        if checkpoint_every and episode_idx % checkpoint_every == 0:
            checkpoint_dir = _write_checkpoint(run_dir, config, episode_idx)
            checkpoint_metrics = read_json(checkpoint_dir / "metrics.json")
            rollback, rollback_reason = _should_rollback_checkpoint(previous_checkpoint_metrics, checkpoint_metrics, continual_cfg)
            rolled_back = rollback and bool(accepted_batch)
            if rolled_back:
                episode_store.remove_records(accepted_batch)
                schema_stats.rebuild(episode_store.all())
                fragments.rebuild(episode_store.all())
                best_by_task = episode_store.best_by_task()
            checkpoint_rows.append(
                {
                    "episode": episode_idx,
                    "checkpoint_dir": str(checkpoint_dir),
                    "accepted_batch_size": len(accepted_batch),
                    "rollback": rolled_back,
                    "rollback_reason": rollback_reason,
                    "solve_rate": checkpoint_metrics.get("exact_task_solve_rate"),
                    "train_consistency": checkpoint_metrics.get("exact_train_pair_consistency_rate"),
                    "dead_copy_rate": checkpoint_metrics.get("dead_copy_trace_rate"),
                    "fallback_rate": checkpoint_metrics.get("fallback_trace_rate"),
                }
            )
            previous_checkpoint_metrics = checkpoint_metrics
            accepted_batch = []
            print(
                (
                    f"[continual] checkpoint episode={episode_idx} "
                    f"solve_rate={checkpoint_metrics.get('exact_task_solve_rate')} "
                    f"train_consistency={checkpoint_metrics.get('exact_train_pair_consistency_rate')} "
                    f"fallback_rate={checkpoint_metrics.get('fallback_trace_rate')} "
                    f"rollback={rolled_back}"
                ),
                flush=True,
            )
        _write_continual_artifacts(
            run_dir,
            episode_store=episode_store,
            schema_stats=schema_stats,
            fragments=fragments,
            rows=rows,
            checkpoint_rows=checkpoint_rows,
            attempts=attempts,
        )

    return run_dir
