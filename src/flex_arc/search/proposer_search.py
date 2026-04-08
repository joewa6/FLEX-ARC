from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from flex_arc.data.types import ArcTask
from flex_arc.perception.handcrafted import HandcraftedObjectProposer
from flex_arc.perception.learned import LearnedSlotObjectProposer
from flex_arc.perception.summary import summarize_worlds
from flex_arc.proposer.dsl_program_proposer import DSLProgramProposer
from flex_arc.proposer.llm_program_proposer import LLMProgramProposer
from flex_arc.proposer.ranking import RankingConfig, rank_verified_candidates
from flex_arc.proposer.trace_adapter import verification_to_explanation
from flex_arc.proposer.verification import verify_candidate
from flex_arc.library.recognition import bias_schema_scores_with_recognizer, propose_library_fragments
from flex_arc.schema.library import rank_schema_candidates
from flex_arc.search.types import SearchResult
from flex_arc.traces.types import TraceGraph, TraceNode
from flex_arc.consistency.types import CandidateExplanation, ConsistencyResult


@dataclass(frozen=True)
class ProposerSearchArtifacts:
    result: SearchResult
    parse_summaries: list[dict[str, Any]]
    candidate_rows: list[dict[str, Any]]
    search_rows: list[dict[str, Any]]
    memory_updates: list[dict[str, Any]] = field(default_factory=list)


def _build_proposer(model_cfg: dict[str, Any], max_parses: int):
    if model_cfg.get("proposer") == "learned_slots":
        return LearnedSlotObjectProposer(
            slot_count=int(model_cfg.get("slot_count", 8)),
            hidden_dim=int(model_cfg.get("hidden_dim", 64)),
        )
    return HandcraftedObjectProposer(max_candidate_parses=max_parses)


def _fallback_explanation(task: ArcTask, parse_id: str, schema_id: str = "fallback") -> CandidateExplanation:
    trace = TraceGraph([TraceNode("n0", "copy", {})], score=0.0)
    train_predictions = [pair.input for pair in task.train_pairs]
    test_predictions = [pair.input for pair in task.test_pairs]
    consistency = ConsistencyResult(
        exact_train_consistency=sum(int(pair.output == pair.input) for pair in task.train_pairs) / len(task.train_pairs),
        compactness=1.0,
        robustness=0.0,
        failures=[],
        ranking_score=-10.0,
        failure_reason="fallback_only",
    )
    return CandidateExplanation(
        candidate_id=f"{task.task_id}:proposer:fallback",
        task_id=task.task_id,
        parse_id=parse_id,
        schema_id=schema_id,
        trace_id="fallback_copy",
        trace=trace,
        train_predictions=train_predictions,
        test_predictions=test_predictions,
        consistency=consistency,
        compactness=1.0,
        failure_reason="fallback_only",
        metadata={"candidate_source": "fallback", "failure_tags": ["fallback_only"]},
        score=-10.0,
    )


def run_baseline_plus_proposer_search(task: ArcTask, config: dict[str, Any]) -> ProposerSearchArtifacts:
    model_cfg = config.get("model", {})
    proposer_cfg = config.get("proposer", {})
    search_cfg = config.get("search", {})
    memory_cfg = config.get("memory", {})
    max_parses = int(model_cfg.get("max_candidate_parses", 4))
    retrieval_top_k = int(search_cfg.get("retrieval_top_k", 5))
    max_steps = int(search_cfg.get("max_steps", proposer_cfg.get("max_total_candidates", 80)))
    worlds = _build_proposer(model_cfg, max_parses).propose(task.train_pairs[0].input)
    parse_summaries = summarize_worlds(task.task_id, worlds)
    dsl = DSLProgramProposer(
        max_candidates_per_schema=int(proposer_cfg.get("max_candidates_per_schema", 16)),
        max_total_candidates=int(proposer_cfg.get("max_total_candidates", 80)),
        allow_fallback=bool(proposer_cfg.get("allow_fallback", False)),
    )
    llm = LLMProgramProposer(enabled=bool(proposer_cfg.get("llm_enabled", False)))
    ranking_cfg = RankingConfig(
        compactness_penalty=float(search_cfg.get("compactness_penalty", 0.05)),
        dead_copy_penalty=float(search_cfg.get("dead_copy_penalty", 1.0)),
        fallback_penalty=float(search_cfg.get("fallback_penalty", 0.75)),
        shape_mismatch_penalty=float(config.get("ranking", {}).get("shape_mismatch_penalty", 0.25)),
        special_case_penalty=float(config.get("ranking", {}).get("special_case_penalty", 0.25)),
    )
    verified = []
    search_rows: list[dict[str, Any]] = []
    steps = 0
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
            result = verify_candidate(task, candidate)
            verified.append(result)
            score = rank_verified_candidates([result], ranking_cfg)[0][1]
            steps += 1
            search_rows.append(
                {
                    "task_id": task.task_id,
                    "step": steps,
                    "candidate_id": candidate.candidate_id,
                    "parse_id": candidate.parse_id,
                    "schema_id": candidate.schema_id,
                    "trace_id": candidate.metadata.get("trace_id", candidate.candidate_id),
                    "candidate_source": candidate.source,
                    "proposal_score": candidate.proposal_score,
                    "ranking_score": score,
                    "exact_train_consistency": result.exact_train_consistency,
                    "failure_reason": result.primary_failure_tag,
                    "failure_tags": result.failure_tags,
                }
            )
            if result.exact_train_consistency == 1.0 or steps >= max_steps:
                break
        if (verified and verified[-1].exact_train_consistency == 1.0) or steps >= max_steps:
            break
    if not verified:
        fallback = _fallback_explanation(task, parse_summaries[0]["parse_id"] if parse_summaries else "none")
        return ProposerSearchArtifacts(SearchResult(fallback, fallback.consistency, 1, "no_candidates"), parse_summaries, [fallback.to_dict()], search_rows)
    ranked = rank_verified_candidates(verified, ranking_cfg)
    best_result, best_score = ranked[0]
    best = verification_to_explanation(task, best_result, score=best_score, candidate_index=0)
    stopped_reason = "exact_consistency" if best_result.exact_train_consistency == 1.0 else "candidate_budget_exhausted"
    candidate_rows = [
        verification_to_explanation(task, result, score=score, candidate_index=idx).to_dict()
        for idx, (result, score) in enumerate(ranked[: int(search_cfg.get("beam_width", 5))])
    ]
    return ProposerSearchArtifacts(SearchResult(best, best.consistency, steps, stopped_reason), parse_summaries, candidate_rows, search_rows)
