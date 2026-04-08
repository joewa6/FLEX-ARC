from __future__ import annotations

from typing import Any

from flex_arc.consistency.types import CandidateExplanation, ConsistencyResult
from flex_arc.data.types import ArcTask
from flex_arc.proposer.verification import VerificationResult


def verification_to_explanation(
    task: ArcTask,
    result: VerificationResult,
    *,
    score: float,
    candidate_index: int,
) -> CandidateExplanation:
    failure_reason = result.primary_failure_tag
    consistency = ConsistencyResult(
        exact_train_consistency=result.exact_train_consistency,
        compactness=result.compactness,
        robustness=result.exact_train_consistency,
        failures=result.failures,
        ranking_score=score,
        failure_reason=failure_reason,
    )
    metadata: dict[str, Any] = {
        **result.candidate.metadata,
        "candidate_source": result.candidate.source,
        "proposal_score": result.candidate.proposal_score,
        "failure_tags": result.failure_tags,
        "execution_error": result.execution_error,
    }
    return CandidateExplanation(
        candidate_id=f"{task.task_id}:proposer:{candidate_index}",
        task_id=task.task_id,
        parse_id=result.candidate.parse_id,
        schema_id=result.candidate.schema_id,
        trace_id=str(result.candidate.metadata.get("trace_id", result.candidate.candidate_id)),
        trace=result.candidate.trace_graph,
        train_predictions=result.train_predictions,
        test_predictions=result.test_predictions,
        consistency=consistency,
        compactness=result.compactness,
        failure_reason=failure_reason,
        params=result.candidate.metadata,
        metadata=metadata,
        score=score,
    )
