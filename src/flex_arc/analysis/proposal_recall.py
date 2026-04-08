from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from flex_arc.data.loader import load_tasks
from flex_arc.data.types import ArcTask, Grid
from flex_arc.operators.execution import execute_trace
from flex_arc.perception.handcrafted import HandcraftedObjectProposer
from flex_arc.perception.learned import LearnedSlotObjectProposer
from flex_arc.perception.summary import summarize_worlds
from flex_arc.proposer.base import ProposedTrace, trace_operator_signature
from flex_arc.proposer.dsl_program_proposer import DSLProgramProposer
from flex_arc.proposer.llm_program_proposer import LLMProgramProposer
from flex_arc.proposer.ranking import RankingConfig, rank_verified_candidates
from flex_arc.proposer.verification import VerificationResult, verify_candidate
from flex_arc.library.recognition import bias_schema_scores_with_recognizer, propose_library_fragments
from flex_arc.schema.library import rank_schema_candidates, task_feature_flags
from flex_arc.schema.types import SchemaTemplate
from flex_arc.traces.types import TraceGraph, TraceNode
from flex_arc.utils.serialization import write_json, write_jsonl

TOP_KS = (1, 5, 10, 20, 50)


@dataclass(frozen=True)
class ProposalRecallResult:
    output_dir: Path
    summary: dict[str, Any]
    task_rows: list[dict[str, Any]]
    candidate_rows: list[dict[str, Any]]


def _colors(grid: Grid) -> set[int]:
    return {value for row in grid for value in row}


def _same_shape(a: Grid, b: Grid | None) -> bool:
    return b is not None and len(a) == len(b) and len(a[0]) == len(b[0])


def _all_trace_fits(task: ArcTask, trace: TraceGraph) -> bool:
    return all(pair.output is not None and execute_trace(pair.input, trace) == pair.output for pair in task.train_pairs)


def classify_task_family(task: ArcTask) -> str:
    """Heuristic family labels for recall diagnostics, not ground truth ARC tags."""
    flags = task_feature_flags(task)
    if flags["identity"]:
        return "identity"
    if flags["constant_output"]:
        return "constant_fill_like"
    if flags["tiled"] and not flags["same_shape"]:
        return "tile_like"
    if flags["cropped"]:
        return "crop_like"
    if flags["same_shape"] and (
        _all_trace_fits(task, TraceGraph([TraceNode("n0", "reflect", {"axis": "horizontal"})]))
        or _all_trace_fits(task, TraceGraph([TraceNode("n0", "reflect", {"axis": "vertical"})]))
        or any(_all_trace_fits(task, TraceGraph([TraceNode("n0", "rotate", {"k": k})])) for k in (1, 2, 3))
    ):
        return "reflect_rotate_like"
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


def classify_candidate_family(candidate: ProposedTrace) -> str:
    ops = {node.operator for node in candidate.trace_graph.nodes}
    trace_id = str(candidate.metadata.get("trace_id", candidate.candidate_id))
    if "fallback" in trace_id:
        return "fallback"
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
    return "other"


def _build_object_proposer(model_cfg: dict[str, Any], max_parses: int):
    if model_cfg.get("proposer") == "learned_slots":
        return LearnedSlotObjectProposer(
            slot_count=int(model_cfg.get("slot_count", 8)),
            hidden_dim=int(model_cfg.get("hidden_dim", 64)),
        )
    return HandcraftedObjectProposer(max_candidate_parses=max_parses)


def _ranking_config(config: dict[str, Any]) -> RankingConfig:
    search_cfg = config.get("search", {})
    ranking_cfg = config.get("ranking", {})
    return RankingConfig(
        compactness_penalty=float(search_cfg.get("compactness_penalty", 0.05)),
        dead_copy_penalty=float(search_cfg.get("dead_copy_penalty", 1.0)),
        fallback_penalty=float(search_cfg.get("fallback_penalty", 0.75)),
        shape_mismatch_penalty=float(ranking_cfg.get("shape_mismatch_penalty", 0.25)),
        special_case_penalty=float(ranking_cfg.get("special_case_penalty", 0.25)),
    )


def _candidate_trace_nodes(candidate: ProposedTrace) -> list[dict[str, Any]]:
    return [{"node_id": node.node_id, "operator": node.operator, "params": node.params} for node in candidate.trace_graph.nodes]


def _schema_row(schema: SchemaTemplate, score: float) -> dict[str, Any]:
    return {"schema_id": schema.schema_id, "score": score, "invariants": schema.invariants, "operator_motifs": schema.operator_motifs}


def generate_verified_candidates_for_task(
    task: ArcTask,
    config: dict[str, Any],
    *,
    candidate_budget: int | None = None,
) -> tuple[list[tuple[VerificationResult, float]], list[dict[str, Any]], list[dict[str, Any]]]:
    model_cfg = config.get("model", {})
    proposer_cfg = config.get("proposer", {})
    search_cfg = config.get("search", {})
    memory_cfg = config.get("memory", {})
    max_parses = int(model_cfg.get("max_candidate_parses", 4))
    retrieval_top_k = int(search_cfg.get("retrieval_top_k", 6))
    budget = int(candidate_budget or search_cfg.get("max_steps", proposer_cfg.get("max_total_candidates", 80)))
    worlds = _build_object_proposer(model_cfg, max_parses).propose(task.train_pairs[0].input)
    parse_summaries = summarize_worlds(task.task_id, worlds)
    dsl = DSLProgramProposer(
        max_candidates_per_schema=int(proposer_cfg.get("max_candidates_per_schema", 16)),
        max_total_candidates=int(proposer_cfg.get("max_total_candidates", budget)),
        allow_fallback=bool(proposer_cfg.get("allow_fallback", False)),
    )
    llm = LLMProgramProposer(enabled=bool(proposer_cfg.get("llm_enabled", False)))
    ranking_cfg = _ranking_config(config)
    verified: list[VerificationResult] = []
    schema_rows: list[dict[str, Any]] = []
    seen_signatures: set[str] = set()
    for parse_summary in parse_summaries:
        schemas = rank_schema_candidates(
            task,
            parse_summary,
            schema_enabled=bool(memory_cfg.get("schema_enabled", True)),
            top_k=retrieval_top_k,
        )
        schemas = bias_schema_scores_with_recognizer(
            task,
            schemas,
            config.get("library", {}).get("recognizer_path"),
            weight=float(config.get("library", {}).get("recognizer_weight", 0.25)),
        )[:retrieval_top_k]
        schema_rows.extend({"parse_id": parse_summary["parse_id"], **_schema_row(schema, score)} for schema, score in schemas)
        proposed = dsl.propose(task=task, parse_summary=parse_summary, schema_hints=schemas)
        proposed.extend(llm.propose(task=task, parse_summary=parse_summary, schema_hints=schemas))
        proposed.extend(
            propose_library_fragments(
                task,
                parse_summary,
                schemas,
                fragments_path=config.get("library", {}).get("fragments_path"),
                recognizer_path=config.get("library", {}).get("recognizer_path"),
                top_k=int(config.get("library", {}).get("max_retrieved_fragments", 8)),
            )
        )
        for candidate in proposed:
            signature = repr((candidate.parse_id, candidate.schema_id, [(node.operator, node.params) for node in candidate.trace_graph.nodes]))
            if signature in seen_signatures:
                continue
            seen_signatures.add(signature)
            verified.append(verify_candidate(task, candidate))
            if len(verified) >= budget:
                return rank_verified_candidates(verified, ranking_cfg), parse_summaries, schema_rows
    return rank_verified_candidates(verified, ranking_cfg), parse_summaries, schema_rows


def _task_status(exact_count: int, best_exact_rank: int | None, best_consistency: float) -> str:
    if best_exact_rank == 1:
        return "correct_ranked_first"
    if best_exact_rank is not None and best_exact_rank <= 20:
        return "correct_in_top_20"
    if best_exact_rank is not None:
        return "correct_ranked_low"
    if best_consistency > 0.0:
        return "partial_only"
    if exact_count == 0:
        return "no_exact_candidate"
    return "unknown"


def _failure_histogram(results: list[VerificationResult]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for result in results:
        if result.failure_tags:
            counts.update(result.failure_tags)
        elif result.exact_train_consistency == 1.0:
            counts.update(["exact"])
        else:
            counts.update(["unknown"])
    return dict(counts)


def _summarize(task_rows: list[dict[str, Any]], candidate_rows: list[dict[str, Any]], *, config: dict[str, Any]) -> dict[str, Any]:
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in task_rows:
        by_family[row["task_family"]].append(row)
    family_summary: dict[str, Any] = {}
    for family, rows in sorted(by_family.items()):
        family_summary[family] = {
            "task_count": len(rows),
            "mean_candidate_count": mean(row["candidate_count"] for row in rows) if rows else 0.0,
            "mean_nonfallback_candidate_count": mean(row["nonfallback_candidate_count"] for row in rows) if rows else 0.0,
            "mean_best_train_consistency": mean(row["best_train_consistency"] for row in rows) if rows else 0.0,
            "exact_candidate_rate": sum(1 for row in rows if row["exact_candidate_count"] > 0) / len(rows),
            "top_k_exact_recall": {
                str(k): sum(1 for row in rows if row["top_k_exact_recall"].get(str(k), False)) / len(rows)
                for k in TOP_KS
            },
            "status_counts": dict(Counter(row["status"] for row in rows)),
            "dominant_failure_tags": dict(Counter(tag for row in rows for tag, count in row["failure_histogram"].items() for _ in range(count)).most_common(10)),
            "top_best_trace_ids": dict(Counter(row.get("best_trace_id") for row in rows).most_common(10)),
            "candidate_family_counts": dict(
                Counter(row["candidate_family"] for row in candidate_rows if row["task_family"] == family).most_common()
            ),
            "exact_hit_task_ids": [row["task_id"] for row in rows if row["exact_candidate_count"] > 0],
            "partial_hit_task_ids": [row["task_id"] for row in rows if row["status"] == "partial_only"],
            "no_exact_task_ids": [row["task_id"] for row in rows if row["exact_candidate_count"] == 0],
        }
    candidate_family_counts = dict(Counter(row["candidate_family"] for row in candidate_rows))
    return {
        "total_tasks": len(task_rows),
        "total_candidates": len(candidate_rows),
        "overall": {
            "mean_candidate_count": mean(row["candidate_count"] for row in task_rows) if task_rows else 0.0,
            "mean_nonfallback_candidate_count": mean(row["nonfallback_candidate_count"] for row in task_rows) if task_rows else 0.0,
            "mean_best_train_consistency": mean(row["best_train_consistency"] for row in task_rows) if task_rows else 0.0,
            "exact_candidate_rate": sum(1 for row in task_rows if row["exact_candidate_count"] > 0) / max(1, len(task_rows)),
            "top_k_exact_recall": {
                str(k): sum(1 for row in task_rows if row["top_k_exact_recall"].get(str(k), False)) / max(1, len(task_rows))
                for k in TOP_KS
            },
            "status_counts": dict(Counter(row["status"] for row in task_rows)),
            "candidate_family_counts": candidate_family_counts,
        },
        "by_task_family": family_summary,
        "config_snapshot": {
            "model": config.get("model", {}),
            "search": config.get("search", {}),
            "proposer": config.get("proposer", {}),
            "ranking": config.get("ranking", {}),
            "memory": config.get("memory", {}),
        },
    }


def _write_markdown_report(output: Path, summary: dict[str, Any], task_rows: list[dict[str, Any]]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Proposal Recall Diagnostics",
        "",
        "This report measures whether the proposer emits at least one train-consistent executable candidate, not final ARC solve rate.",
        "",
        "## Overall",
        "",
        f"- Tasks: {summary['total_tasks']}",
        f"- Candidates: {summary['total_candidates']}",
        f"- Exact candidate rate: {summary['overall']['exact_candidate_rate']:.4f}",
        f"- Mean best train consistency: {summary['overall']['mean_best_train_consistency']:.4f}",
        f"- Mean candidates per task: {summary['overall']['mean_candidate_count']:.2f}",
        "",
        "Top-k exact recall:",
    ]
    for k, value in summary["overall"]["top_k_exact_recall"].items():
        lines.append(f"- top-{k}: {value:.4f}")
    lines.extend(["", "Status counts:"])
    for key, value in summary["overall"]["status_counts"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "Candidate family counts:"])
    for key, value in summary["overall"]["candidate_family_counts"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## By Task Family", ""])
    for family, data in summary["by_task_family"].items():
        lines.extend(
            [
                f"### {family}",
                f"- Tasks: {data['task_count']}",
                f"- Exact candidate rate: {data['exact_candidate_rate']:.4f}",
                f"- Mean best train consistency: {data['mean_best_train_consistency']:.4f}",
                f"- Mean candidates: {data['mean_candidate_count']:.2f}",
                "- Top-k exact recall: " + ", ".join(f"{k}={v:.4f}" for k, v in data["top_k_exact_recall"].items()),
                f"- Status counts: {data['status_counts']}",
                f"- Dominant failure tags: {data['dominant_failure_tags']}",
                "",
            ]
        )
    failing = [row for row in task_rows if row["exact_candidate_count"] == 0]
    lines.extend(["## First Tasks With No Exact Candidate", ""])
    for row in failing[:50]:
        lines.append(
            f"- {row['task_id']} family={row['task_family']} best={row['best_train_consistency']:.3f} "
            f"best_trace={row.get('best_trace_id')} failures={row['failure_histogram']}"
        )
    output.write_text("\n".join(lines) + "\n")


def _write_outputs(output_dir: Path, summary: dict[str, Any], task_rows: list[dict[str, Any]], candidate_rows: list[dict[str, Any]]) -> None:
    write_json(output_dir / "proposal_recall_summary.json", summary)
    write_jsonl(output_dir / "proposal_recall_tasks.jsonl", task_rows)
    write_jsonl(output_dir / "proposal_recall_candidates.jsonl", candidate_rows)
    _write_markdown_report(output_dir / "proposal_recall_report.md", summary, task_rows)


def run_proposal_recall_diagnostics(
    config: dict[str, Any],
    *,
    dataset: str = "arc_agi_1",
    split: str = "train",
    processed_root: str | Path = "data/processed",
    limit: int | None = None,
    output_dir: str | Path = "outputs/reports/proposal_recall",
    candidate_budget: int | None = None,
    progress_every: int = 25,
) -> ProposalRecallResult:
    tasks = load_tasks(dataset, split, processed_root, limit=limit)
    output_dir = Path(output_dir)
    task_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    for task_index, task in enumerate(tasks, start=1):
        ranked, parse_summaries, schema_rows = generate_verified_candidates_for_task(task, config, candidate_budget=candidate_budget)
        results = [result for result, _ in ranked]
        top_result = ranked[0][0] if ranked else None
        fallback_candidate_count = sum(1 for result in results if "fallback" in str(result.candidate.metadata.get("trace_id", "")))
        dead_copy_candidate_count = sum(
            1 for result in results if result.candidate.metadata.get("trace_id") == "copy" and result.exact_train_consistency < 1.0
        )
        failure_counts = _failure_histogram(results)
        top_trace_ids = dict(Counter(result.candidate.metadata.get("trace_id", result.candidate.candidate_id) for result in results[:10]).most_common())
        top_operator_signatures = dict(Counter(trace_operator_signature(result.candidate.trace_graph) for result in results[:10]).most_common())
        exact_ranks = [rank for rank, (result, _score) in enumerate(ranked, start=1) if result.exact_train_consistency == 1.0]
        best_exact_rank = min(exact_ranks) if exact_ranks else None
        best_result = ranked[0][0] if ranked else None
        best_score = ranked[0][1] if ranked else 0.0
        best_consistency = best_result.exact_train_consistency if best_result else 0.0
        exact_count = len(exact_ranks)
        family = classify_task_family(task)
        top_k_recall = {str(k): bool(best_exact_rank is not None and best_exact_rank <= k) for k in TOP_KS}
        task_rows.append(
            {
                "task_id": task.task_id,
                "dataset": task.dataset,
                "split": task.split,
                "task_family": family,
                "train_pair_count": len(task.train_pairs),
                "test_pair_count": len(task.test_pairs),
                "parse_count": len(parse_summaries),
                "schema_count": len(schema_rows),
                "candidate_count": len(ranked),
                "nonfallback_candidate_count": len(ranked) - fallback_candidate_count,
                "fallback_candidate_count": fallback_candidate_count,
                "dead_copy_candidate_count": dead_copy_candidate_count,
                "shape_mismatch_candidate_count": failure_counts.get("shape_mismatch", 0),
                "color_mismatch_candidate_count": failure_counts.get("color_mismatch", 0),
                "wrong_transform_candidate_count": failure_counts.get("wrong_transform", 0),
                "exact_candidate_count": exact_count,
                "best_exact_rank": best_exact_rank,
                "top1_train_consistency": top_result.exact_train_consistency if top_result else 0.0,
                "best_train_consistency": best_consistency,
                "best_ranking_score": best_score,
                "best_candidate_id": best_result.candidate.candidate_id if best_result else None,
                "best_schema_id": best_result.candidate.schema_id if best_result else None,
                "best_trace_id": best_result.candidate.metadata.get("trace_id") if best_result else None,
                "best_candidate_family": classify_candidate_family(best_result.candidate) if best_result else None,
                "best_candidate_source": best_result.candidate.source if best_result else None,
                "best_failure_tag": best_result.primary_failure_tag if best_result else None,
                "top_k_exact_recall": top_k_recall,
                "status": _task_status(exact_count, best_exact_rank, best_consistency),
                "failure_histogram": failure_counts,
                "top_trace_ids": top_trace_ids,
                "top_operator_signatures": top_operator_signatures,
                "parse_summaries": parse_summaries,
                "schema_candidates": schema_rows,
            }
        )
        for rank, (result, score) in enumerate(ranked, start=1):
            candidate = result.candidate
            candidate_rows.append(
                {
                    "task_id": task.task_id,
                    "task_family": family,
                    "rank": rank,
                    "candidate_id": candidate.candidate_id,
                    "parse_id": candidate.parse_id,
                    "schema_id": candidate.schema_id,
                    "trace_id": candidate.metadata.get("trace_id", candidate.candidate_id),
                    "candidate_source": candidate.source,
                    "candidate_family": classify_candidate_family(candidate),
                    "proposal_family": classify_candidate_family(candidate),
                    "operator_signature": trace_operator_signature(candidate.trace_graph),
                    "trace_nodes": _candidate_trace_nodes(candidate),
                    "proposal_score": candidate.proposal_score,
                    "ranking_score": score,
                    "exact_train_consistency": result.exact_train_consistency,
                    "compactness": result.compactness,
                    "failure_tags": result.failure_tags,
                    "primary_failure_tag": result.primary_failure_tag,
                    "execution_error": result.execution_error,
                    "metadata": candidate.metadata,
                }
            )
        if progress_every > 0 and (task_index % progress_every == 0 or task_index == len(tasks)):
            partial_summary = _summarize(task_rows, candidate_rows, config=config)
            _write_outputs(output_dir, partial_summary, task_rows, candidate_rows)
            print(
                "[proposal-recall] "
                f"tasks={task_index}/{len(tasks)} "
                f"exact_candidate_rate={partial_summary['overall']['exact_candidate_rate']:.4f} "
                f"mean_best_consistency={partial_summary['overall']['mean_best_train_consistency']:.4f}",
                flush=True,
            )
    summary = _summarize(task_rows, candidate_rows, config=config)
    _write_outputs(output_dir, summary, task_rows, candidate_rows)
    return ProposalRecallResult(output_dir, summary, task_rows, candidate_rows)
