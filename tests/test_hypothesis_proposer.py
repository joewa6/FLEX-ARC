from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.hypothesis.hypothesis_proposer import propose_task_hypotheses
from flex_arc.hypothesis.pair_delta_encoder import encode_task_deltas


def test_hypothesis_proposer_emits_global_color_map() -> None:
    task = ArcTask(
        task_id="recolor",
        dataset="synthetic",
        split="train",
        train_pairs=[
            ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]]),
            ArcPair(input=[[0, 1], [1, 0]], output=[[0, 2], [2, 0]]),
        ],
        test_pairs=[ArcPair(input=[[1]], output=[[2]])],
    )
    hypotheses = propose_task_hypotheses(task, encode_task_deltas(task), {"model": {"max_candidate_parses": 4}})
    trace_ids = {item.trace_id for item in hypotheses}
    template_types = {item.template_type for item in hypotheses}
    assert "color_map" in trace_ids
    assert "global_color_permutation" in template_types


def test_hypothesis_proposer_merges_teacher_candidates_when_enabled() -> None:
    task = ArcTask(
        task_id="teacher_recolor",
        dataset="synthetic",
        split="train",
        train_pairs=[
            ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]]),
            ArcPair(input=[[0, 1], [1, 0]], output=[[0, 2], [2, 0]]),
        ],
        test_pairs=[ArcPair(input=[[1]], output=[[2]])],
    )
    hypotheses = propose_task_hypotheses(
        task,
        encode_task_deltas(task),
        {
            "model": {"max_candidate_parses": 4},
            "hypothesis": {
                "teacher_enabled": True,
                "teacher_merge_base_proposals": True,
                "teacher_candidate_budget": 16,
                "teacher_top_k_per_source": 8,
            },
            "teacher": {
                "enabled_sources": ["perspective_teacher"],
                "synthetic_sources": [],
                "perspective_teacher": {"enabled": True, "top_k": 8},
            },
        },
    )
    assert any(item.source_generator == "teacher_perspective_teacher" for item in hypotheses)
    assert any(item.trace_id == "color_map" for item in hypotheses)
