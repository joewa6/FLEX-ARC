from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.hypothesis.plan5_solver import run_plan5_solver


def test_plan5_solver_solves_simple_color_map_task() -> None:
    task = ArcTask(
        task_id="recolor",
        dataset="synthetic",
        split="train",
        train_pairs=[
            ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]]),
            ArcPair(input=[[0, 1], [1, 0]], output=[[0, 2], [2, 0]]),
        ],
        test_pairs=[ArcPair(input=[[1, 1], [0, 0]], output=[[2, 2], [0, 0]])],
    )
    artifacts = run_plan5_solver(
        task,
        {
            "model": {"max_candidate_parses": 4},
            "search": {"beam_width": 5, "max_steps": 40},
            "controller": {"repair_enabled": True},
            "hypothesis": {"max_hypotheses": 20, "repair_budget": 2},
        },
    )
    assert artifacts.result.consistency is not None
    assert artifacts.result.consistency.exact_train_consistency == 1.0
    assert artifacts.result.explanation is not None
    assert artifacts.result.explanation.trace_id == "color_map"
