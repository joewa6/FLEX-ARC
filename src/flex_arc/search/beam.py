from __future__ import annotations

from flex_arc.consistency.engine import evaluate_trace_consistency
from flex_arc.consistency.types import CandidateExplanation
from flex_arc.data.types import ArcTask
from flex_arc.search.types import SearchResult
from flex_arc.traces.types import TraceGraph


def beam_search_traces(
    task: ArcTask,
    traces: list[TraceGraph],
    *,
    beam_width: int = 5,
    compactness_penalty: float = 0.05,
) -> SearchResult:
    best = None
    best_consistency = None
    steps = 0
    for trace in sorted(traces, key=lambda t: t.score, reverse=True)[:beam_width]:
        steps += 1
        consistency = evaluate_trace_consistency(task, trace, compactness_penalty=compactness_penalty)
        explanation = CandidateExplanation(
            candidate_id=f"trace:{steps}",
            task_id=task.task_id,
            parse_id="unknown",
            schema_id="unknown",
            trace_id=f"trace:{steps}",
            trace=trace,
            consistency=consistency,
            compactness=consistency.compactness,
            failure_reason=consistency.failure_reason,
            score=consistency.ranking_score,
        )
        if best_consistency is None or consistency.ranking_score > best_consistency.ranking_score:
            best = explanation
            best_consistency = consistency
        if consistency.exact_train_consistency == 1.0:
            return SearchResult(explanation, consistency, steps, "exact_consistency")
    return SearchResult(best, best_consistency, steps, "beam_exhausted")
