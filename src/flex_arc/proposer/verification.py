from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from flex_arc.consistency.engine import localize_failure
from flex_arc.data.types import ArcTask, Grid
from flex_arc.operators.execution import execute_trace
from flex_arc.proposer.base import ProposedTrace


@dataclass(frozen=True)
class VerificationResult:
    candidate: ProposedTrace
    train_predictions: list[Grid]
    test_predictions: list[Grid]
    exact_train_consistency: float
    compactness: float
    failures: list[dict[str, Any]] = field(default_factory=list)
    failure_tags: list[str] = field(default_factory=list)
    execution_error: str | None = None

    @property
    def primary_failure_tag(self) -> str | None:
        return self.failure_tags[0] if self.failure_tags else None


def _normalize_failure_tag(raw: str, candidate: ProposedTrace, pred: Grid, expected: Grid | None) -> str:
    if "fallback" in candidate.metadata.get("trace_id", ""):
        return "fallback_only"
    if candidate.metadata.get("trace_id") == "copy" and pred != expected:
        return "dead_copy"
    if raw == "output_shape_mismatch":
        return "shape_mismatch"
    if raw == "color_set_mismatch":
        return "color_mismatch"
    if raw == "operator_output_mismatch":
        return "wrong_transform"
    if raw == "missing_expected_output":
        return "execution_error"
    return raw


def execute_candidate_on_train_pairs(task: ArcTask, candidate: ProposedTrace) -> list[Grid]:
    return [execute_trace(pair.input, candidate.trace_graph) for pair in task.train_pairs]


def check_exact_train_consistency(task: ArcTask, candidate: ProposedTrace) -> float:
    predictions = execute_candidate_on_train_pairs(task, candidate)
    correct = sum(int(pair.output is not None and predictions[idx] == pair.output) for idx, pair in enumerate(task.train_pairs))
    return correct / len(task.train_pairs)


def collect_failure_reasons(task: ArcTask, candidate: ProposedTrace, predictions: list[Grid]) -> tuple[list[dict[str, Any]], list[str]]:
    failures: list[dict[str, Any]] = []
    tags: list[str] = []
    for idx, pair in enumerate(task.train_pairs):
        if pair.output is not None and predictions[idx] == pair.output:
            continue
        raw = localize_failure(predictions[idx], pair.output)
        tag = _normalize_failure_tag(raw, candidate, predictions[idx], pair.output)
        tags.append(tag)
        failures.append({"pair_index": idx, "type": tag, "raw_type": raw, "predicted": predictions[idx], "expected": pair.output})
    return failures, tags


def verify_candidate(task: ArcTask, candidate: ProposedTrace) -> VerificationResult:
    try:
        train_predictions = execute_candidate_on_train_pairs(task, candidate)
        test_predictions = [execute_trace(pair.input, candidate.trace_graph) for pair in task.test_pairs]
        failures, tags = collect_failure_reasons(task, candidate, train_predictions)
        exact = (len(task.train_pairs) - len(failures)) / len(task.train_pairs)
        return VerificationResult(candidate, train_predictions, test_predictions, exact, float(len(candidate.trace_graph.nodes)), failures, tags)
    except Exception as exc:  # pragma: no cover - defensive guard for experimental candidates
        return VerificationResult(candidate, [], [], 0.0, float(len(candidate.trace_graph.nodes)), [], ["execution_error"], str(exc))


def check_exact_train_consistency_result(result: VerificationResult) -> bool:
    return result.exact_train_consistency == 1.0


def score_candidate_explanation(result: VerificationResult, config=None) -> float:
    from flex_arc.proposer.ranking import score_candidate_explanation as _score

    return _score(result, config)
