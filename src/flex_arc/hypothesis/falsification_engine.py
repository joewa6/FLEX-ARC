from __future__ import annotations

from collections import Counter
from typing import Any

from flex_arc.data.types import ArcTask, Grid
from flex_arc.hypothesis.binding_rule_inferer import infer_bindings_for_hypothesis
from flex_arc.hypothesis.types import HypothesisCandidate, HypothesisEvaluation, PairwiseFalsification
from flex_arc.operators.execution import execute_trace


def _grid_consistency(predicted: Grid, target: Grid | None) -> float:
    if target is None:
        return 0.0
    if len(predicted) != len(target) or len(predicted[0]) != len(target[0]):
        return 0.0
    total = len(target) * len(target[0])
    correct = sum(int(predicted[r][c] == target[r][c]) for r, row in enumerate(target) for c, _ in enumerate(row))
    return correct / max(1, total)


def _failure_type(binding_success: bool, predicted: Grid, target: Grid | None, hypothesis: HypothesisCandidate) -> str | None:
    if target is None:
        return "unknown_failure"
    if not binding_success:
        return "binding_failure"
    if predicted == target:
        return None
    if len(predicted) != len(target) or len(predicted[0]) != len(target[0]):
        return "shape_mismatch"
    pred_colors = {value for row in predicted for value in row}
    target_colors = {value for row in target for value in row}
    if pred_colors != target_colors:
        return "wrong_parameter" if hypothesis.template_type in {"global_color_permutation", "subset_recolor", "constant_fill"} else "color_mismatch"
    if len(hypothesis.operator_graph.nodes) > 1:
        return "composition_order_failure"
    if _grid_consistency(predicted, target) > 0.0:
        return "partial_local_match"
    return "wrong_transform_class"


def _sharedness_score(hypothesis: HypothesisCandidate, bindings: list[dict[str, Any]]) -> float:
    if not bindings:
        return 0.0
    if hypothesis.binding_rule_type == "static_params":
        return 1.0
    successes = sum(int(item["success"]) for item in bindings) / len(bindings)
    unique_param_shapes = len({repr(sorted(item["params"].keys())) for item in bindings})
    unique_param_values = len({repr(item["params"]) for item in bindings})
    return max(0.0, successes - 0.1 * max(0, unique_param_shapes - 1) - 0.05 * max(0, unique_param_values - 1))


def falsify_hypothesis(task: ArcTask, hypothesis: HypothesisCandidate) -> HypothesisEvaluation:
    bindings = infer_bindings_for_hypothesis(task, hypothesis)
    pair_results: list[PairwiseFalsification] = []
    for binding, pair in zip(bindings, task.train_pairs):
        predicted = execute_trace(pair.input, hypothesis.operator_graph)
        consistency = _grid_consistency(predicted, pair.output)
        failure_type = _failure_type(binding.success, predicted, pair.output, hypothesis)
        pair_results.append(
            PairwiseFalsification(
                pair_index=binding.pair_index,
                exact=pair.output is not None and predicted == pair.output,
                consistency=consistency,
                predicted=predicted,
                target=pair.output,
                failure_type=failure_type,
                diagnostics={**binding.diagnostics, "binding_success": binding.success},
            )
        )
    exact_consistency = sum(int(item.exact) for item in pair_results) / max(1, len(pair_results))
    mean_pair_consistency = sum(item.consistency for item in pair_results) / max(1, len(pair_results))
    failure_hist = Counter(item.failure_type or "exact" for item in pair_results)
    compactness = 1.0 / max(1, len(hypothesis.operator_graph.nodes))
    binding_rows = [binding.to_dict() for binding in bindings]
    sharedness = _sharedness_score(hypothesis, binding_rows)
    falsification_score = exact_consistency + 0.5 * mean_pair_consistency + 0.1 * sharedness
    return HypothesisEvaluation(
        hypothesis=hypothesis,
        bindings=bindings,
        pair_results=pair_results,
        exact_consistency=exact_consistency,
        mean_pair_consistency=mean_pair_consistency,
        falsification_score=falsification_score,
        compactness=compactness,
        cross_example_sharedness_score=sharedness,
        failure_summary={
            "dominant_failure": failure_hist.most_common(1)[0][0] if failure_hist else None,
            "failure_histogram": dict(failure_hist),
            "localized_pairs": [item.to_dict() for item in pair_results],
            "binding_diagnostics": binding_rows,
            "binding_success_fraction": sum(int(binding.success) for binding in bindings) / max(1, len(bindings)),
            "binding_consistency_score": sharedness,
        },
        test_predictions=[execute_trace(pair.input, hypothesis.operator_graph) for pair in task.test_pairs],
    )
