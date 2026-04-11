"""
JEPA feature extraction.

Two feature vectors are produced:
  - delta_vec  : encodes the pairwise transformation (X -> X')
  - script_vec : encodes a candidate edit script

Both vectors are fixed-length floats, normalized by the caller.

All keys referenced below are expected in the dataset row dict produced by
``build_pair_script_feature_row`` (script_features.py) enriched with script
metadata by ``jepa_dataset.py``.
"""
from __future__ import annotations

from typing import Any

# ------------------------------------------------------------------ #
# Delta feature keys (from build_pair_script_feature_row)
# ------------------------------------------------------------------ #

_DELTA_NUMERIC_KEYS: list[str] = [
    "input_shape_h",
    "input_shape_w",
    "output_shape_h",
    "output_shape_w",
    "shape_delta_h",
    "shape_delta_w",
    "same_shape",
    "changed_fraction",
    "input_component_count",
    "output_component_count",
    "palette_in_size",
    "palette_out_size",
    "palette_delta_size",
    "translation_dr",
    "translation_dc",
    "tile_rows",
    "tile_cols",
    "crop_matches_bbox",
    "matched_correspondence_count",
    "matched_input_fraction",
    "matched_output_fraction",
    "invariant_color_fraction",
    "invariant_area_fraction",
    "invariant_shape_fraction",
    "invariant_position_fraction",
    "all_translation_equal",
    "post_crop_same_shape",
    "post_crop_exact",
    "post_crop_changed_fraction",
    "post_crop_palette_delta_size",
    "post_crop_consistent_color_map",
    "post_crop_non_identity_color_map_size",
    "crop_then_recolor_exact",
    "crop_then_recolor_mapping_size",
    "recolor_then_crop_exact",
    "recolor_then_crop_mapping_size",
    "crop_vs_recolor_crop_order_gap",
]

DELTA_DIM = len(_DELTA_NUMERIC_KEYS)  # 37

# ------------------------------------------------------------------ #
# Script feature keys
# ------------------------------------------------------------------ #

# Canonical values for one-hot encoding
TEMPLATE_TYPES = [
    "reflect_rotate",
    "constant_fill",
    "recolor",
    "crop",
    "translate",
    "tile",
    "compose",
    "other",
]

EDIT_TYPES = [
    "reflect",
    "rotate",
    "fill",
    "recolor",
    "crop",
    "translate",
    "tile",
    "none",
    "unknown",
    "other",
]

SHAPE_BEHAVIORS = ["shrink", "grow", "same", "unknown"]

BINDING_TYPES = [
    "static_params",
    "dynamic_params",
    "object_binding",
    "global_binding",
    "other",
]

def _onehot(value: str, vocab: list[str]) -> list[float]:
    value_lower = str(value).lower()
    result = [0.0] * len(vocab)
    for i, v in enumerate(vocab):
        if value_lower == v.lower():
            result[i] = 1.0
            return result
    result[-1] = 1.0  # "other" bucket
    return result


SCRIPT_DIM = (
    len(TEMPLATE_TYPES)    # template_type one-hot
    + len(EDIT_TYPES)      # first_edit one-hot
    + len(EDIT_TYPES)      # second_edit one-hot
    + len(SHAPE_BEHAVIORS) # shape_behavior one-hot
    + len(BINDING_TYPES)   # binding_rule_type one-hot
    + 6                    # numeric: proposal_score, composition_depth, has_second_edit,
                           #          script_length, is_global, uses_correspondence
)


# ------------------------------------------------------------------ #
# Public API
# ------------------------------------------------------------------ #

def encode_delta_features(row: dict[str, Any]) -> list[float]:
    """Return fixed-length float vector from a pair-delta row."""
    return [float(row.get(k, 0.0)) for k in _DELTA_NUMERIC_KEYS]


def encode_script_features(row: dict[str, Any]) -> list[float]:
    """
    Return fixed-length float vector from a script descriptor row.

    The row may come from:
    - A jepa_dataset row (has template_type, first_edit, second_edit, etc.)
    - A HypothesisCandidate dict (has same keys via candidate_to_script_row helper)
    """
    template_oh  = _onehot(str(row.get("template_type", "other")), TEMPLATE_TYPES)
    first_oh     = _onehot(str(row.get("first_edit", "unknown")), EDIT_TYPES)
    second_oh    = _onehot(str(row.get("second_edit", "none")), EDIT_TYPES)
    shape_oh     = _onehot(str(row.get("expected_output_shape_behavior", "unknown")), SHAPE_BEHAVIORS)
    binding_oh   = _onehot(str(row.get("binding_rule_type", "other")), BINDING_TYPES)

    numeric = [
        float(row.get("proposal_score", 0.0)),
        float(min(row.get("composition_depth", 0), 3)) / 3.0,
        float(row.get("has_second_edit", row.get("has_second_step", 0))),
        float(min(row.get("script_length", 1), 4)) / 4.0,
        float(row.get("is_global", row.get("global_or_local_is_global", 1))),
        float(row.get("uses_correspondence", row.get("uses_object_correspondence", 0))),
    ]

    return template_oh + first_oh + second_oh + shape_oh + binding_oh + numeric


def candidate_to_script_row(candidate: Any) -> dict[str, Any]:
    """
    Convert a HypothesisCandidate to a script row dict suitable for
    encode_script_features().

    ``candidate`` may be a HypothesisCandidate dataclass or a dict with the
    same fields (as returned from search_summary.jsonl).
    """
    if isinstance(candidate, dict):
        return candidate

    nodes = list(candidate.operator_graph.nodes)
    first_op = nodes[0].operator if nodes else "unknown"
    second_op = nodes[1].operator if len(nodes) > 1 else "none"

    return {
        "template_type": candidate.template_type,
        "binding_rule_type": candidate.binding_rule_type,
        "composition_depth": candidate.composition_depth,
        "proposal_score": float(candidate.proposal_score),
        "expected_output_shape_behavior": candidate.expected_output_shape_behavior,
        "is_global": int(candidate.global_or_local == "global"),
        "uses_correspondence": int(candidate.uses_object_correspondence),
        "has_second_edit": int(len(nodes) > 1),
        "has_second_step": int(len(nodes) > 1),
        "script_length": len(nodes),
        "first_edit": first_op,
        "second_edit": second_op,
    }
