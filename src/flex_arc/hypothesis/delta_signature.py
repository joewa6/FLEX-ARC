from __future__ import annotations

from flex_arc.hypothesis.signature import trace_operator_multiset_signature
from flex_arc.hypothesis.types import HypothesisCandidate


def candidate_delta_signature(candidate: HypothesisCandidate) -> str:
    payload = {
        "family": candidate.template_family or candidate.expected_family,
        "shape_behavior": candidate.expected_output_shape_behavior,
        "composition_depth": int(candidate.composition_depth),
        "global_or_local": candidate.global_or_local,
        "uses_object_correspondence": bool(candidate.uses_object_correspondence),
        "uses_subset_selection": bool(candidate.uses_subset_selection),
        "uses_motif_extraction": bool(candidate.uses_motif_extraction),
        "operator_multiset": trace_operator_multiset_signature(candidate.operator_graph),
    }
    return repr(payload)
