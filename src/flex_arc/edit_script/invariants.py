from __future__ import annotations

from statistics import mean

from flex_arc.edit_script.types import ComponentCorrespondence


def summarize_invariants(
    correspondences: list[ComponentCorrespondence],
    *,
    input_component_count: int,
    output_component_count: int,
) -> dict[str, float | bool | int]:
    matched = len(correspondences)
    if not correspondences:
        return {
            "matched_correspondence_count": 0,
            "matched_input_fraction": 0.0,
            "matched_output_fraction": 0.0,
            "color_invariant_fraction": 0.0,
            "area_invariant_fraction": 0.0,
            "shape_invariant_fraction": 0.0,
            "position_invariant_fraction": 0.0,
            "all_translation_equal": False,
        }
    translations = {(item.translation["dr"], item.translation["dc"]) for item in correspondences}
    return {
        "matched_correspondence_count": matched,
        "matched_input_fraction": matched / max(1, input_component_count),
        "matched_output_fraction": matched / max(1, output_component_count),
        "color_invariant_fraction": mean(float(item.color_equal) for item in correspondences),
        "area_invariant_fraction": mean(float(item.area_equal) for item in correspondences),
        "shape_invariant_fraction": mean(float(item.shape_equal) for item in correspondences),
        "position_invariant_fraction": mean(float(item.translation["dr"] == 0 and item.translation["dc"] == 0) for item in correspondences),
        "all_translation_equal": len(translations) == 1,
    }
