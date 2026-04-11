from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.hypothesis.falsification_engine import falsify_hypothesis
from flex_arc.hypothesis.hypothesis_repair import propose_repairs
from flex_arc.hypothesis.pair_delta_encoder import encode_task_deltas
from flex_arc.hypothesis.types import HypothesisCandidate
from flex_arc.traces.types import TraceGraph, TraceNode


def test_hypothesis_repair_proposes_alternate_transform() -> None:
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
    bad = HypothesisCandidate(
        hypothesis_id="rotate:bad",
        task_id=task.task_id,
        template_type="reflect_rotate",
        binding_rule_type="static_params",
        operator_graph=TraceGraph([TraceNode("n0", "reflect", {"axis": "horizontal"})]),
        trace_id="candidate_reflect_horizontal",
        expected_family="reflect_rotate_like",
        proposal_score=0.2,
    )
    evaluation = falsify_hypothesis(task, bad)
    repairs = propose_repairs(task, evaluation, encode_task_deltas(task), {"model": {"max_candidate_parses": 4}})
    assert any(candidate.trace_id == "candidate_rotate_2" or candidate.trace_id == "rotate_2" for candidate, _ in repairs)


def test_hypothesis_repair_sweeps_constant_fill_parameter() -> None:
    task = ArcTask(
        task_id="fill",
        dataset="synthetic",
        split="train",
        train_pairs=[
            ArcPair(input=[[1, 2], [3, 4]], output=[[7, 7], [7, 7]]),
            ArcPair(input=[[0, 5], [6, 0]], output=[[7, 7], [7, 7]]),
        ],
        test_pairs=[ArcPair(input=[[8, 9], [0, 1]], output=[[7, 7], [7, 7]])],
    )
    bad = HypothesisCandidate(
        hypothesis_id="fill:bad",
        task_id=task.task_id,
        template_type="constant_fill",
        binding_rule_type="static_params",
        operator_graph=TraceGraph([TraceNode("n0", "resize_fill", {"height": 2, "width": 2, "value": 3})]),
        trace_id="candidate_resize_fill_2x2_3",
        expected_family="constant_fill_like",
        proposal_score=0.6,
    )
    evaluation = falsify_hypothesis(task, bad)
    assert evaluation.failure_summary["dominant_failure"] == "wrong_parameter"
    repairs = propose_repairs(task, evaluation, encode_task_deltas(task), {"model": {"max_candidate_parses": 4}}, budget=9)
    repaired = [candidate for candidate, _ in repairs if candidate.operator_graph.nodes[0].params.get("value") == 7]
    assert repaired
    assert falsify_hypothesis(task, repaired[0]).exact_consistency == 1.0


def test_hypothesis_repair_adds_color_map_after_reflect() -> None:
    task = ArcTask(
        task_id="reflect_recolor",
        dataset="synthetic",
        split="train",
        train_pairs=[
            ArcPair(input=[[1, 2], [0, 0]], output=[[0, 0], [3, 4]]),
            ArcPair(input=[[2, 1], [0, 0]], output=[[0, 0], [4, 3]]),
        ],
        test_pairs=[ArcPair(input=[[1, 1], [0, 0]], output=[[0, 0], [3, 3]])],
    )
    bad = HypothesisCandidate(
        hypothesis_id="reflect_recolor:bad",
        task_id=task.task_id,
        template_type="reflect_rotate",
        binding_rule_type="static_params",
        operator_graph=TraceGraph([TraceNode("n0", "reflect", {"axis": "horizontal"})]),
        trace_id="candidate_reflect_horizontal",
        expected_family="reflect_rotate_like",
        proposal_score=0.2,
    )
    evaluation = falsify_hypothesis(task, bad)
    assert evaluation.failure_summary["dominant_failure"] == "color_mismatch"
    repairs = propose_repairs(task, evaluation, encode_task_deltas(task), {"model": {"max_candidate_parses": 4}}, budget=3)
    repaired = [candidate for candidate, _ in repairs if [node.operator for node in candidate.operator_graph.nodes] == ["reflect", "color_map"]]
    assert repaired
    assert falsify_hypothesis(task, repaired[0]).exact_consistency == 1.0
