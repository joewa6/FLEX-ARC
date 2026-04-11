__all__ = [
    "encode_task_deltas",
    "propose_task_hypotheses",
    "infer_bindings_for_hypothesis",
    "falsify_hypothesis",
    "propose_repairs",
    "rank_hypothesis_evaluations",
]


def __getattr__(name: str):
    if name == "encode_task_deltas":
        from flex_arc.hypothesis.pair_delta_encoder import encode_task_deltas

        return encode_task_deltas
    if name == "propose_task_hypotheses":
        from flex_arc.hypothesis.hypothesis_proposer import propose_task_hypotheses

        return propose_task_hypotheses
    if name == "infer_bindings_for_hypothesis":
        from flex_arc.hypothesis.binding_rule_inferer import infer_bindings_for_hypothesis

        return infer_bindings_for_hypothesis
    if name == "falsify_hypothesis":
        from flex_arc.hypothesis.falsification_engine import falsify_hypothesis

        return falsify_hypothesis
    if name == "propose_repairs":
        from flex_arc.hypothesis.hypothesis_repair import propose_repairs

        return propose_repairs
    if name == "rank_hypothesis_evaluations":
        from flex_arc.hypothesis.compactness_ranker import rank_hypothesis_evaluations

        return rank_hypothesis_evaluations
    raise AttributeError(name)
