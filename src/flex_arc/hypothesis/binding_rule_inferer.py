from __future__ import annotations

from typing import Any

from flex_arc.data.types import ArcTask
from flex_arc.hypothesis.types import BindingInference, HypothesisCandidate
from flex_arc.traces.inference import apply_selector, infer_background, selected_bbox


def _binding_for_pair(pair_index: int, rule_type: str, params: dict[str, Any], success: bool, diagnostics: dict[str, Any]) -> BindingInference:
    return BindingInference(pair_index=pair_index, rule_type=rule_type, success=success, params=params, diagnostics=diagnostics)


def infer_bindings_for_hypothesis(task: ArcTask, hypothesis: HypothesisCandidate) -> list[BindingInference]:
    bindings: list[BindingInference] = []
    node = hypothesis.operator_graph.nodes[0] if hypothesis.operator_graph.nodes else None
    for pair_index, pair in enumerate(task.train_pairs):
        if node is None:
            bindings.append(_binding_for_pair(pair_index, "empty", False, {}, {"reason": "empty_operator_graph"}))
            continue
        params = dict(node.params)
        diagnostics: dict[str, Any] = {}
        success = True
        if "selector" in params:
            selector = params["selector"]
            cells = apply_selector(pair.input, selector)
            diagnostics["selected_cell_count"] = len(cells)
            diagnostics["selected_bbox"] = list(selected_bbox(pair.input, selector)) if cells else None
            if not cells:
                success = False
                diagnostics["reason"] = "selector_empty"
        if node.operator in {"extract_nonzero_bbox", "crop_object_bbox", "mask_tile_pattern"}:
            diagnostics["background"] = int(params.get("background", infer_background(pair.input)))
        bindings.append(_binding_for_pair(pair_index, hypothesis.binding_rule_type, params, success, diagnostics))
    return bindings
