from __future__ import annotations

from pathlib import Path
from typing import Any

from flex_arc.data.loader import load_tasks
from flex_arc.evaluation.baselines import HybridSymbolicSolver, build_solver
from flex_arc.evaluation.metrics import MetricAccumulator, grid_exact
from flex_arc.perception.handcrafted import HandcraftedObjectProposer
from flex_arc.perception.summary import summarize_worlds
from flex_arc.search.baseline_plus import run_baseline_plus_search
from flex_arc.search.proposer_search import run_baseline_plus_proposer_search
from flex_arc.scene_graph.builder import build_scene_graph
from flex_arc.utils.logging import make_run_dir, persist_run_artifacts
from flex_arc.utils.serialization import write_jsonl


def evaluate_tasks(
    tasks,
    *,
    solver_name: str = "hybrid_symbolic",
    max_candidate_parses: int = 4,
    config: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    acc = MetricAccumulator()
    rows: list[dict[str, Any]] = []
    parse_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    search_rows: list[dict[str, Any]] = []
    memory_rows: list[dict[str, Any]] = []
    proposer = HandcraftedObjectProposer(max_candidate_parses=max_candidate_parses)
    for task in tasks:
        if solver_name in {"baseline_plus", "baseline_plus_proposer"}:
            artifacts = run_baseline_plus_proposer_search(task, config or {}) if solver_name == "baseline_plus_proposer" else run_baseline_plus_search(task, config or {})
            explanation = artifacts.result.explanation
            if explanation is None or artifacts.result.consistency is None:
                raise RuntimeError(f"{solver_name} did not produce an explanation for {task.task_id}")
            predictions = []
            exact_tests = 0
            for idx, pair in enumerate(task.test_pairs):
                pred = explanation.test_predictions[idx]
                exact = grid_exact(pred, pair.output)
                exact_tests += int(exact)
                predictions.append({"test_index": idx, "prediction": pred, "exact": exact, "expected": pair.output})
            parse_rows.extend(artifacts.parse_summaries)
            candidate_rows.extend(artifacts.candidate_rows)
            search_rows.extend(artifacts.search_rows)
            memory_rows.extend(artifacts.memory_updates)
            revision_history = explanation.metadata.get("revision_history", [])
            selected_trace = explanation.trace_id
            selected_source = explanation.metadata.get("candidate_source", "baseline_plus")
            task_search_rows = [row for row in artifacts.search_rows if row.get("task_id") == task.task_id]
            row = {
                "task_id": task.task_id,
                "solver": solver_name,
                "selected_schema": explanation.schema_id,
                "selected_trace": selected_trace,
                "selected_candidate_source": selected_source,
                "selected_parse": explanation.parse_id,
                "task_solved": exact_tests == len(task.test_pairs),
                "num_tests": len(task.test_pairs),
                "exact_tests": exact_tests,
                "train_consistency": artifacts.result.consistency.exact_train_consistency,
                "search_steps": artifacts.result.steps,
                "revisions": len(revision_history),
                "parse_switches": int("switch_parse" in revision_history),
                "schema_switches": int("switch_schema" in revision_history),
                "trace_reuse": int(explanation.metadata.get("trace_reuse_score", 0.0) > 0),
                "fallback_trace": "fallback" in selected_trace or "fallback_only" in explanation.metadata.get("failure_tags", []),
                "copy_trace": selected_trace in {"copy", "fallback_copy"} or selected_trace.endswith("_fallback_copy"),
                "dead_copy_trace": ("copy" in selected_trace) and artifacts.result.consistency.exact_train_consistency < 1.0,
                "compactness": artifacts.result.consistency.compactness,
                "retrieval_hits": explanation.metadata.get("retrieval_hits", 0),
                "schema_retrieval_count": len({row["schema_id"] for row in artifacts.search_rows}),
                "memory_updates": len(artifacts.memory_updates),
                "candidate_count": len(task_search_rows),
                "nonfallback_candidate_count": sum(1 for item in task_search_rows if "fallback" not in str(item.get("trace_id", ""))),
                "scene_nodes": explanation.metadata.get("parse_summary", {}).get("graph_nodes", 0),
                "scene_edges": explanation.metadata.get("parse_summary", {}).get("graph_edges", 0),
                "failure_reason": artifacts.result.consistency.failure_reason,
                "stopped_reason": artifacts.result.stopped_reason,
                "predictions": predictions,
            }
        else:
            solver = build_solver(solver_name, task)
            predictions = []
            exact_tests = 0
            for idx, pair in enumerate(task.test_pairs):
                pred = solver.predict(task, pair.input)
                exact = grid_exact(pred, pair.output)
                exact_tests += int(exact)
                predictions.append({"test_index": idx, "prediction": pred, "exact": exact, "expected": pair.output})
            worlds = proposer.propose(task.train_pairs[0].input)
            summaries = summarize_worlds(task.task_id, worlds)
            parse_rows.extend(summaries)
            graph = build_scene_graph(worlds[0])
            train_consistency = solver.train_consistency(task)
            row = {
                "task_id": task.task_id,
                "solver": solver.selected.name if isinstance(solver, HybridSymbolicSolver) and solver.selected else solver.name,
                "task_solved": exact_tests == len(task.test_pairs),
                "num_tests": len(task.test_pairs),
                "exact_tests": exact_tests,
                "train_consistency": train_consistency,
                "search_steps": 1,
                "revisions": 0 if train_consistency == 1.0 else 1,
                "parse_switches": max(0, len(worlds) - 1),
                "schema_switches": 0,
                "trace_reuse": 0,
                "fallback_trace": False,
                "copy_trace": False,
                "dead_copy_trace": False,
                "compactness": solver.compactness(),
                "retrieval_hits": 0,
                "schema_retrieval_count": 0,
                "memory_updates": 0,
                "scene_nodes": len(graph.nodes),
                "scene_edges": len(graph.edges),
                "predictions": predictions,
            }
        acc.add(row)
        rows.append(row)
    metrics = acc.compute()
    metrics["num_predictions"] = sum(row["num_tests"] for row in rows)
    metrics["_artifacts"] = {
        "parse_summaries": parse_rows,
        "candidate_explanations": candidate_rows,
        "search_summary": search_rows,
        "memory_updates": memory_rows,
    }
    return metrics, rows


def run_evaluation(config: dict[str, Any], *, run_name: str | None = None) -> Path:
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    run_cfg = config.get("run", {})
    split = data_cfg.get("eval_split", "validation")
    tasks = load_tasks(
        data_cfg.get("dataset", "arc_agi_1"),
        split,
        data_cfg.get("processed_root", "data/processed"),
        limit=data_cfg.get("debug_limit"),
    )
    metrics, rows = evaluate_tasks(
        tasks,
        solver_name=model_cfg.get("solver", "hybrid_symbolic"),
        max_candidate_parses=int(model_cfg.get("max_candidate_parses", 4)),
        config=config,
    )
    out_dir = make_run_dir(run_cfg.get("output_dir", "outputs/runs"), run_name or run_cfg.get("name", "eval"))
    write_jsonl(out_dir / "predictions.jsonl", rows)
    artifacts = metrics.pop("_artifacts", {})
    write_jsonl(out_dir / "parse_summaries.jsonl", artifacts.get("parse_summaries", []))
    write_jsonl(out_dir / "candidate_explanations.jsonl", artifacts.get("candidate_explanations", []))
    write_jsonl(out_dir / "search_summary.jsonl", artifacts.get("search_summary", []))
    write_jsonl(out_dir / "memory_updates.jsonl", artifacts.get("memory_updates", []))
    persist_run_artifacts(out_dir, config, metrics)
    return out_dir
