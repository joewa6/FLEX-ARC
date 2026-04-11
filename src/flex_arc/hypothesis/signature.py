from __future__ import annotations

from collections import Counter
from typing import Any

from flex_arc.hypothesis.types import HypothesisCandidate
from flex_arc.traces.types import TraceGraph


def canonicalize_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): canonicalize_value(value[key]) for key in sorted(value, key=lambda item: str(item))}
    if isinstance(value, (list, tuple)):
        return [canonicalize_value(item) for item in value]
    if isinstance(value, float):
        return round(float(value), 6)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            return int(stripped)
        return stripped
    return value


def trace_operator_signature(trace: TraceGraph) -> str:
    nodes = [
        {
            "operator": node.operator,
            "params": canonicalize_value(node.params),
        }
        for node in trace.nodes
    ]
    return repr(nodes)


def trace_operator_multiset_signature(trace: TraceGraph) -> str:
    counter = Counter(node.operator for node in trace.nodes)
    return repr(sorted(counter.items()))


def candidate_subset_signature(candidate: HypothesisCandidate) -> str:
    selectors: list[Any] = []
    for node in candidate.operator_graph.nodes:
        selector = node.params.get("selector")
        if selector is not None:
            selectors.append(canonicalize_value(selector))
    if not selectors:
        return "none"
    return repr(selectors)


def candidate_binding_signature(candidate: HypothesisCandidate) -> str:
    payload = {
        "binding_rule_type": candidate.binding_rule_type,
        "binding_params": canonicalize_value(candidate.binding_params),
        "subset_signature": candidate_subset_signature(candidate),
    }
    return repr(payload)


def candidate_action_signature(candidate: HypothesisCandidate) -> str:
    payload = {
        "template_family": candidate.template_family or candidate.expected_family,
        "template_type": candidate.template_type,
        "operators": [node.operator for node in candidate.operator_graph.nodes],
        "subset_signature": candidate_subset_signature(candidate),
    }
    return repr(payload)
