from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.hypothesis.binding_rule_inferer import infer_bindings_for_hypothesis
from flex_arc.hypothesis.types import HypothesisCandidate
from flex_arc.traces.types import TraceGraph, TraceNode


def test_binding_rule_inferer_resolves_selector_bindings() -> None:
    task = ArcTask(
        task_id="bind",
        dataset="synthetic",
        split="train",
        train_pairs=[
            ArcPair(input=[[1, 0], [0, 0]], output=[[2, 0], [0, 0]]),
            ArcPair(input=[[0, 0], [0, 1]], output=[[0, 0], [0, 2]]),
        ],
        test_pairs=[ArcPair(input=[[1]], output=[[2]])],
    )
    hypothesis = HypothesisCandidate(
        hypothesis_id="bind:h",
        task_id=task.task_id,
        template_type="subset_recolor",
        binding_rule_type="selector:color",
        operator_graph=TraceGraph([TraceNode("n0", "recolor_mask", {"source": 1, "target": 2, "selector": {"type": "color", "color": 1}})]),
        trace_id="recolor_color",
        expected_family="recolor_like",
        proposal_score=0.8,
    )
    bindings = infer_bindings_for_hypothesis(task, hypothesis)
    assert all(item.success for item in bindings)
    assert bindings[0].diagnostics["selected_cell_count"] == 1

