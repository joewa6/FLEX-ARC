from __future__ import annotations

from flex_arc.augment.task_perspectives import TaskPerspective
from flex_arc.proposer.base import ProposedTrace


def lift_candidate_to_canonical(candidate: ProposedTrace, perspective: TaskPerspective) -> ProposedTrace:
    # Full trace conjugation is operator-specific. The first safe implementation only
    # lifts identity-perspective candidates and leaves others as explicitly marked
    # non-lifted diagnostics.
    if perspective.name != "identity":
        return ProposedTrace(
            candidate.candidate_id,
            candidate.parse_id,
            candidate.schema_id,
            candidate.trace_graph,
            candidate.source,
            candidate.proposal_score,
            {**candidate.metadata, "not_lifted_perspective": perspective.name},
        )
    return candidate
