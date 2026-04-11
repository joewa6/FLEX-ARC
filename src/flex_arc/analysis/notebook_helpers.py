from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import ListedColormap

from flex_arc.data.loader import load_tasks
from flex_arc.data.types import ArcTask, Grid
from flex_arc.operators.execution import execute_trace
from flex_arc.traces.types import TraceEdge, TraceGraph, TraceNode
from flex_arc.utils.serialization import read_json, read_jsonl

ARC_COLORS = [
    "#000000",
    "#0074D9",
    "#FF4136",
    "#2ECC40",
    "#FFDC00",
    "#AAAAAA",
    "#F012BE",
    "#FF851B",
    "#7FDBFF",
    "#870C25",
]

ARC_CMAP = ListedColormap(ARC_COLORS)


def load_task_index(
    dataset: str = "arc_agi_1",
    split: str = "train",
    processed_root: str | Path = "data/processed",
) -> dict[str, ArcTask]:
    return {task.task_id: task for task in load_tasks(dataset, split, processed_root)}


def load_json_artifacts(summary_path: str | Path, tasks_path: str | Path, candidates_path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    return read_json(summary_path), read_jsonl(tasks_path), read_jsonl(candidates_path)


def task_rows_frame(task_rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(task_rows)
    if not frame.empty:
        frame["best_exact_rank"] = frame["best_exact_rank"].astype("Int64")
    return frame


def candidate_rows_frame(candidate_rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(candidate_rows)


def trace_from_candidate_row(row: dict[str, Any]) -> TraceGraph:
    if "trace" in row:
        trace = row["trace"]
        nodes = [TraceNode(node["node_id"], node["operator"], dict(node.get("params", {}))) for node in trace.get("nodes", [])]
        edges = [TraceEdge(edge["source"], edge["target"]) for edge in trace.get("edges", [])]
        return TraceGraph(nodes=nodes, edges=edges, score=float(trace.get("score", 0.0)), source_trace_ids=list(trace.get("source_trace_ids", [])))
    nodes = [TraceNode(node["node_id"], node["operator"], dict(node.get("params", {}))) for node in row.get("trace_nodes", [])]
    edges = [TraceEdge(nodes[idx].node_id, nodes[idx + 1].node_id) for idx in range(len(nodes) - 1)]
    return TraceGraph(nodes=nodes, edges=edges)


def load_run_artifacts(run_dir: str | Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    resolved_config: dict[str, Any] = {}
    if (run_dir / "resolved_config.yaml").exists():
        with (run_dir / "resolved_config.yaml").open("r", encoding="utf-8") as handle:
            resolved_config = yaml.safe_load(handle) or {}
    return {
        "metrics": read_json(run_dir / "metrics.json"),
        "resolved_config": resolved_config,
        "candidate_rows": read_jsonl(run_dir / "candidate_explanations.jsonl"),
        "search_rows": read_jsonl(run_dir / "search_summary.jsonl"),
        "pair_delta_rows": read_jsonl(run_dir / "parse_summaries.jsonl"),
        "hypothesis_report": read_json(run_dir / "hypothesis_report.json") if (run_dir / "hypothesis_report.json").exists() else {},
        "hypothesis_error_buckets": read_json(run_dir / "hypothesis_error_buckets.json") if (run_dir / "hypothesis_error_buckets.json").exists() else {},
    }


def search_rows_frame(search_rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(search_rows)
    if frame.empty:
        return frame
    for column in ["step", "proposal_score", "exact_train_consistency", "mean_pair_consistency", "cross_example_sharedness_score"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def pair_delta_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    for column in ["pair_index", "changed_fraction", "input_component_count", "output_component_count"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def plot_arc_grid(ax, grid: Grid, title: str | None = None) -> None:
    arr = np.array(grid, dtype=int)
    ax.imshow(arr, cmap=ARC_CMAP, vmin=0, vmax=9, interpolation="nearest")
    ax.set_xticks(np.arange(-0.5, arr.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, arr.shape[0], 1), minor=True)
    ax.grid(which="minor", color="#555555", linewidth=0.5)
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    if title:
        ax.set_title(title, fontsize=10)


def plot_task_pairs(task: ArcTask, *, max_pairs: int | None = None, suptitle: str | None = None):
    pairs = task.train_pairs[:max_pairs] if max_pairs is not None else task.train_pairs
    fig, axes = plt.subplots(len(pairs), 2, figsize=(6, max(2.5, len(pairs) * 2.8)))
    if len(pairs) == 1:
        axes = np.array([axes])
    for idx, pair in enumerate(pairs):
        plot_arc_grid(axes[idx, 0], pair.input, f"train[{idx}] input")
        plot_arc_grid(axes[idx, 1], pair.output or pair.input, f"train[{idx}] output")
    if suptitle:
        fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout()
    return fig


def plot_candidate_on_task(task: ArcTask, candidate_row: dict[str, Any], *, max_pairs: int | None = 3):
    pairs = task.train_pairs[:max_pairs] if max_pairs is not None else task.train_pairs
    fig, axes = plt.subplots(len(pairs), 3, figsize=(9, max(2.6, len(pairs) * 2.8)))
    if len(pairs) == 1:
        axes = np.array([axes])
    train_predictions = candidate_row.get("train_predictions")
    trace = None if train_predictions else trace_from_candidate_row(candidate_row)
    for idx, pair in enumerate(pairs):
        if train_predictions and idx < len(train_predictions):
            predicted = train_predictions[idx]
        else:
            predicted = execute_trace(pair.input, trace)
        plot_arc_grid(axes[idx, 0], pair.input, f"train[{idx}] input")
        plot_arc_grid(axes[idx, 1], pair.output or pair.input, f"train[{idx}] target")
        title = f"pred ({candidate_row['trace_id']})"
        if idx == 0:
            title = f"pred [{candidate_row['schema_id']}]"
        plot_arc_grid(axes[idx, 2], predicted, title)
    candidate_family = candidate_row.get("candidate_family") or candidate_row.get("metadata", {}).get("expected_family") or candidate_row.get("schema_id", "unknown")
    rank = candidate_row.get("rank", candidate_row.get("step", "?"))
    consistency = candidate_row.get("exact_train_consistency")
    if consistency is None:
        consistency = candidate_row.get("consistency", {}).get("exact_train_consistency", 0.0)
    fig.suptitle(
        f"{task.task_id} | {candidate_family} | rank={rank} | consistency={float(consistency):.3f}",
        fontsize=12,
    )
    fig.tight_layout()
    return fig


def top_candidate_rows(candidate_rows: list[dict[str, Any]], task_id: str, *, limit: int = 5) -> list[dict[str, Any]]:
    rows = [row for row in candidate_rows if row["task_id"] == task_id]
    return sorted(
        rows,
        key=lambda row: (
            row.get("rank", 10**9),
            -row.get("consistency", {}).get("exact_train_consistency", row.get("exact_train_consistency", 0.0)),
            -row.get("consistency", {}).get("ranking_score", row.get("ranking_score", 0.0)),
        ),
    )[:limit]


def top_search_rows(search_rows: list[dict[str, Any]], task_id: str, *, limit: int = 10) -> list[dict[str, Any]]:
    rows = [row for row in search_rows if row["task_id"] == task_id]
    return sorted(
        rows,
        key=lambda row: (
            -float(row.get("exact_train_consistency", 0.0)),
            -float(row.get("mean_pair_consistency", 0.0)),
            int(row.get("step", 10**9)),
        ),
    )[:limit]


def hypothesis_template_frame(error_buckets: dict[str, Any]) -> pd.DataFrame:
    rows = [{"template_type": key, "count": value} for key, value in error_buckets.get("template_histogram", {}).items()]
    return pd.DataFrame(rows).sort_values("count", ascending=False) if rows else pd.DataFrame(columns=["template_type", "count"])


def hypothesis_failure_frame(error_buckets: dict[str, Any]) -> pd.DataFrame:
    rows = [{"failure_type": key, "count": value} for key, value in error_buckets.get("failure_histogram", {}).items()]
    return pd.DataFrame(rows).sort_values("count", ascending=False) if rows else pd.DataFrame(columns=["failure_type", "count"])


def hypothesis_binding_frame(error_buckets: dict[str, Any]) -> pd.DataFrame:
    rows = [{"binding_rule_type": key, "count": value} for key, value in error_buckets.get("binding_rule_histogram", {}).items()]
    return pd.DataFrame(rows).sort_values("count", ascending=False) if rows else pd.DataFrame(columns=["binding_rule_type", "count"])


def family_comparison_frame(base_summary: dict[str, Any], recognizer_summary: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    all_families = sorted(set(base_summary["by_task_family"]) | set(recognizer_summary["by_task_family"]))
    for family in all_families:
        base = base_summary["by_task_family"].get(family, {})
        rec = recognizer_summary["by_task_family"].get(family, {})
        rows.append(
            {
                "task_family": family,
                "base_exact_candidate_rate": base.get("exact_candidate_rate", 0.0),
                "recognizer_exact_candidate_rate": rec.get("exact_candidate_rate", 0.0),
                "delta_exact_candidate_rate": rec.get("exact_candidate_rate", 0.0) - base.get("exact_candidate_rate", 0.0),
                "base_mean_best_train_consistency": base.get("mean_best_train_consistency", 0.0),
                "recognizer_mean_best_train_consistency": rec.get("mean_best_train_consistency", 0.0),
                "delta_mean_best_train_consistency": rec.get("mean_best_train_consistency", 0.0) - base.get("mean_best_train_consistency", 0.0),
                "base_task_count": base.get("task_count", 0),
                "recognizer_task_count": rec.get("task_count", 0),
            }
        )
    return pd.DataFrame(rows).sort_values(["delta_exact_candidate_rate", "delta_mean_best_train_consistency"], ascending=False)


def continual_schema_frame(path: str | Path) -> pd.DataFrame:
    rows = read_jsonl(path)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["average_consistency"] = frame["average_consistency"].astype(float)
    return frame.sort_values(["solved_count", "average_consistency"], ascending=False)


def top_episode_summary(path: str | Path) -> dict[str, Any]:
    rows = read_jsonl(path)
    schemas = Counter(row["schema_id"] for row in rows)
    traces = Counter(row["trace_id"] for row in rows)
    return {
        "accepted_count": len(rows),
        "solved_count": sum(1 for row in rows if row.get("solved")),
        "top_schemas": schemas.most_common(10),
        "top_traces": traces.most_common(10),
    }
