from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.hypothesis.falsification_engine import falsify_hypothesis
from flex_arc.hypothesis.types import HypothesisCandidate
from flex_arc.traces.types import TraceGraph, TraceNode


def test_falsification_engine_scores_exact_shared_hypothesis() -> None:
    task = ArcTask(
        task_id="rotate",
        dataset="synthetic",
        split="train",
        train_pairs=[
            ArcPair(input=[[1, 2], [0, 0]], output=[[0, 0], [2, 1]]),
            ArcPair(input=[[0, 3], [4, 0]], output=[[0, 4], [3, 0]]),
        ],
        test_pairs=[ArcPair(input=[[5, 0], [0, 0]], output=[[0, 0], [0, 5]])],
    )
    hypothesis = HypothesisCandidate(
        hypothesis_id="rotate:h",
        task_id=task.task_id,
        template_type="reflect_rotate",
        binding_rule_type="static_params",
        operator_graph=TraceGraph([TraceNode("n0", "rotate", {"k": 2})]),
        trace_id="rotate_2",
        expected_family="reflect_rotate_like",
        proposal_score=0.2,
    )
    evaluation = falsify_hypothesis(task, hypothesis)
    assert evaluation.exact_consistency == 1.0
    assert evaluation.failure_summary["dominant_failure"] == "exact"

