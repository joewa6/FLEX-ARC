from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass, field
from typing import Any

from flex_arc.consistency.engine import evaluate_trace_consistency
from flex_arc.consistency.types import CandidateExplanation
from flex_arc.data.types import ArcTask
from flex_arc.memory.store import ReasoningMemory
from flex_arc.operators.execution import execute_trace
from flex_arc.perception.handcrafted import HandcraftedObjectProposer
from flex_arc.perception.learned import LearnedSlotObjectProposer
from flex_arc.perception.summary import summarize_worlds
from flex_arc.schema.library import rank_schema_candidates
from flex_arc.schema.encoder import encode_task_family
from flex_arc.schema.retriever import retrieve_schemas
from flex_arc.schema.types import SchemaTemplate
from flex_arc.search.types import SearchResult
from flex_arc.traces.factory import TraceCandidate, make_trace_candidates, trace_embedding


@dataclass(frozen=True)
class BaselinePlusSearchArtifacts:
    result: SearchResult
    parse_summaries: list[dict[str, Any]]
    candidate_rows: list[dict[str, Any]]
    search_rows: list[dict[str, Any]]
    memory_updates: list[dict[str, Any]] = field(default_factory=list)


def _trace_signature(trace_candidate: TraceCandidate, parse_id: str, schema_id: str) -> str:
    nodes = tuple((node.operator, tuple(sorted(node.params.items()))) for node in trace_candidate.trace.nodes)
    return repr((parse_id, schema_id, nodes))


def _predict_tests(task: ArcTask, trace_candidate: TraceCandidate) -> list[list[list[int]]]:
    return [execute_trace(pair.input, trace_candidate.trace) for pair in task.test_pairs]


def _predict_train(task: ArcTask, trace_candidate: TraceCandidate) -> list[list[list[int]]]:
    return [execute_trace(pair.input, trace_candidate.trace) for pair in task.train_pairs]


def _memory_trace_reuse_score(memory: ReasoningMemory | None, query: list[float], top_k: int, enabled: bool) -> tuple[float, int, list[tuple[str, float]]]:
    if not enabled or memory is None:
        return 0.0, 0, []
    hits = memory.traces.retrieve(query, top_k=top_k)
    if not hits:
        return 0.0, 0, []
    return hits[0][1], len(hits), hits


def _build_proposer(model_cfg: dict[str, Any], max_parses: int):
    if model_cfg.get("proposer") == "learned_slots":
        return LearnedSlotObjectProposer(
            slot_count=int(model_cfg.get("slot_count", 8)),
            hidden_dim=int(model_cfg.get("hidden_dim", 64)),
        )
    return HandcraftedObjectProposer(max_candidate_parses=max_parses)


def _update_memory(
    memory: ReasoningMemory | None,
    task: ArcTask,
    candidate: CandidateExplanation,
    schema: SchemaTemplate,
    *,
    schema_updates_enabled: bool,
    trace_updates_enabled: bool,
) -> list[dict[str, Any]]:
    if memory is None or candidate.consistency is None or candidate.consistency.exact_train_consistency < 1.0:
        return []
    if not schema_updates_enabled and not trace_updates_enabled:
        return []
    stamp = dt.datetime.now(dt.timezone.utc).isoformat()
    trace_id = f"{task.dataset}:{task.task_id}:{candidate.trace_id}"
    schema_id = f"{schema.schema_id}:{task.task_id}"
    embedding = trace_embedding(task, candidate.trace)
    updates = []
    if trace_updates_enabled:
        memory.traces.add(trace_id, candidate.trace, embedding)
        updates.append("trace")
    if schema_updates_enabled:
        memory.schemas.add(
            SchemaTemplate(
                schema_id=schema_id,
                embedding=encode_task_family(task),
                invariants=list(schema.invariants),
                operator_motifs=list(schema.operator_motifs),
                metadata={"updated_at": stamp, "source_task": task.task_id, "dataset": task.dataset, "base_schema_id": schema.schema_id},
            )
        )
        updates.append("schema")
    memory.save()
    return [{"task_id": task.task_id, "trace_id": trace_id, "schema_id": schema_id, "updated_at": stamp, "updates": updates}]


def _rank_schemas_with_memory(
    task: ArcTask,
    parse_summary: dict,
    *,
    memory: ReasoningMemory | None,
    schema_enabled: bool,
    top_k: int,
) -> list[tuple[SchemaTemplate, float]]:
    ranked = rank_schema_candidates(task, parse_summary, schema_enabled=schema_enabled, top_k=top_k)
    if not schema_enabled or memory is None or not memory.schemas.all():
        return ranked
    memory_ranked = retrieve_schemas(encode_task_family(task), memory.schemas.all(), top_k=top_k)
    combined: dict[str, tuple[SchemaTemplate, float]] = {schema.schema_id: (schema, score) for schema, score in ranked}
    for schema, score in memory_ranked:
        combined[schema.schema_id] = (schema, score + 0.25)
    return sorted(combined.values(), key=lambda item: item[1], reverse=True)[:top_k]


def run_baseline_plus_search(task: ArcTask, config: dict[str, Any]) -> BaselinePlusSearchArtifacts:
    model_cfg = config.get("model", {})
    search_cfg = config.get("search", {})
    memory_cfg = config.get("memory", {})
    controller_cfg = config.get("controller", {})
    max_parses = int(model_cfg.get("max_candidate_parses", 4))
    beam_width = int(search_cfg.get("beam_width", 5))
    max_steps = int(search_cfg.get("max_steps", 50))
    compactness_penalty = float(search_cfg.get("compactness_penalty", 0.05))
    fallback_penalty = float(search_cfg.get("fallback_penalty", 0.1))
    dead_copy_penalty = float(search_cfg.get("dead_copy_penalty", 0.5))
    retrieval_top_k = int(search_cfg.get("retrieval_top_k", 5))
    proposer = _build_proposer(model_cfg, max_parses)
    worlds = proposer.propose(task.train_pairs[0].input)
    parse_summaries = summarize_worlds(task.task_id, worlds)
    memory = ReasoningMemory(memory_cfg.get("root", "data/cache/memory")) if any(
        memory_cfg.get(key, True) for key in ("schema_enabled", "trace_enabled", "updates_enabled")
    ) else None

    candidates: list[tuple[CandidateExplanation, SchemaTemplate, float, int, list[tuple[str, float]]]] = []
    seen: set[str] = set()
    steps = 0
    search_rows: list[dict[str, Any]] = []
    for parse_summary in parse_summaries:
        schemas = _rank_schemas_with_memory(
            task,
            parse_summary,
            memory=memory,
            schema_enabled=bool(memory_cfg.get("schema_enabled", True)),
            top_k=retrieval_top_k,
        )
        for schema, schema_score in schemas:
            for trace_candidate in make_trace_candidates(task, schema.schema_id):
                signature = _trace_signature(trace_candidate, parse_summary["parse_id"], schema.schema_id)
                if signature in seen:
                    continue
                seen.add(signature)
                steps += 1
                reuse_score, retrieval_hits, trace_hits = _memory_trace_reuse_score(
                    memory,
                    trace_embedding(task, trace_candidate.trace),
                    retrieval_top_k,
                    bool(memory_cfg.get("trace_enabled", True)),
                )
                consistency = evaluate_trace_consistency(
                    task,
                    trace_candidate.trace,
                    compactness_penalty=compactness_penalty,
                    schema_score=schema_score,
                    trace_reuse_score=reuse_score,
                )
                train_predictions = _predict_train(task, trace_candidate)
                test_predictions = _predict_tests(task, trace_candidate)
                revision_history: list[str] = []
                if consistency.failure_reason and controller_cfg.get("feedback_enabled", True):
                    if controller_cfg.get("uncertainty_switching", True) and parse_summary.get("parse_score", 1.0) < float(search_cfg.get("uncertainty_threshold", 0.35)):
                        revision_history.append("switch_parse")
                    if schema_score < 0.25:
                        revision_history.append("switch_schema")
                    if controller_cfg.get("repair_enabled", True):
                        if consistency.failure_reason in {"color_set_mismatch", "operator_output_mismatch"}:
                            revision_history.append("patch_operator")
                        if consistency.failure_reason == "output_shape_mismatch":
                            revision_history.append("retune_params")
                    if trace_hits:
                        revision_history.append("splice_trace")
                dead_copy = trace_candidate.trace_id == "copy" and consistency.exact_train_consistency < 1.0
                fallback = "fallback" in trace_candidate.trace_id
                candidate_score = (
                    consistency.ranking_score
                    + trace_candidate.prior_score * 0.01
                    - (fallback_penalty if fallback else 0.0)
                    - (dead_copy_penalty if dead_copy else 0.0)
                )
                candidate = CandidateExplanation(
                    candidate_id=f"{task.task_id}:{len(candidates)}",
                    task_id=task.task_id,
                    parse_id=parse_summary["parse_id"],
                    schema_id=schema.schema_id,
                    trace_id=trace_candidate.trace_id,
                    trace=trace_candidate.trace,
                    train_predictions=train_predictions,
                    test_predictions=test_predictions,
                    consistency=consistency,
                    compactness=consistency.compactness,
                    failure_reason=consistency.failure_reason,
                    params=trace_candidate.metadata or {},
                    metadata={
                        "schema_score": schema_score,
                        "trace_prior_score": trace_candidate.prior_score,
                        "trace_reuse_score": reuse_score,
                        "retrieval_hits": retrieval_hits,
                        "revision_history": revision_history,
                        "parse_summary": parse_summary,
                    },
                    score=candidate_score,
                )
                candidates.append((candidate, schema, reuse_score, retrieval_hits, trace_hits))
                search_rows.append(
                    {
                        "task_id": task.task_id,
                        "step": steps,
                        "candidate_id": candidate.candidate_id,
                        "parse_id": candidate.parse_id,
                        "schema_id": candidate.schema_id,
                        "trace_id": candidate.trace_id,
                        "ranking_score": candidate.score,
                        "exact_train_consistency": consistency.exact_train_consistency,
                        "failure_reason": consistency.failure_reason,
                        "revision_history": revision_history,
                    }
                )
                if consistency.exact_train_consistency == 1.0 or steps >= max_steps:
                    break
            if steps >= max_steps or (candidates and candidates[-1][0].consistency and candidates[-1][0].consistency.exact_train_consistency == 1.0):
                break
        if steps >= max_steps or (candidates and candidates[-1][0].consistency and candidates[-1][0].consistency.exact_train_consistency == 1.0):
            break
    if not candidates:
        raise RuntimeError(f"No baseline_plus candidates generated for task {task.task_id}")
    candidates = sorted(candidates, key=lambda item: item[0].score, reverse=True)[:beam_width]
    best_candidate, best_schema, _, _, _ = candidates[0]
    stopped_reason = "exact_consistency" if best_candidate.consistency and best_candidate.consistency.exact_train_consistency == 1.0 else "beam_exhausted"
    memory_updates = _update_memory(
        memory,
        task,
        best_candidate,
        best_schema,
        schema_updates_enabled=bool(memory_cfg.get("updates_enabled", True)) and bool(memory_cfg.get("schema_enabled", True)),
        trace_updates_enabled=bool(memory_cfg.get("updates_enabled", True)) and bool(memory_cfg.get("trace_enabled", True)),
    )
    return BaselinePlusSearchArtifacts(
        result=SearchResult(best_candidate, best_candidate.consistency, steps, stopped_reason),
        parse_summaries=parse_summaries,
        candidate_rows=[candidate.to_dict() for candidate, *_ in candidates],
        search_rows=search_rows,
        memory_updates=memory_updates,
    )
