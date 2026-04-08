from __future__ import annotations

from flex_arc.data.types import ArcTask
from flex_arc.operators.execution import execute_trace
from flex_arc.traces.types import TraceGraph
from flex_arc.consistency.types import ConsistencyResult


def localize_failure(predicted: list[list[int]], expected: list[list[int]] | None) -> str:
    if expected is None:
        return "missing_expected_output"
    if len(predicted) != len(expected) or len(predicted[0]) != len(expected[0]):
        return "output_shape_mismatch"
    pred_colors = {value for row in predicted for value in row}
    exp_colors = {value for row in expected for value in row}
    if pred_colors != exp_colors:
        return "color_set_mismatch"
    return "operator_output_mismatch"


def evaluate_trace_consistency(
    task: ArcTask,
    trace: TraceGraph,
    *,
    compactness_penalty: float = 0.05,
    schema_score: float = 0.0,
    trace_reuse_score: float = 0.0,
) -> ConsistencyResult:
    failures = []
    correct = 0
    for idx, pair in enumerate(task.train_pairs):
        pred = execute_trace(pair.input, trace)
        if pred == pair.output:
            correct += 1
        else:
            failures.append(
                {
                    "pair_index": idx,
                    "type": localize_failure(pred, pair.output),
                    "predicted": pred,
                    "expected": pair.output,
                }
            )
    exact = correct / len(task.train_pairs)
    compactness = float(len(trace.nodes))
    failure_reason = failures[0]["type"] if failures else None
    score = exact - compactness_penalty * compactness + 0.05 * schema_score + 0.02 * trace_reuse_score
    return ConsistencyResult(exact, compactness, robustness=exact, failures=failures, ranking_score=score, failure_reason=failure_reason)
