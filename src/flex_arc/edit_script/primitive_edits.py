from __future__ import annotations

from flex_arc.edit_script.types import PrimitiveEdit

OPERATOR_TO_EDIT = {
    "copy": "identity",
    "color_map": "recolor",
    "recolor": "recolor",
    "recolor_mask": "recolor",
    "delete_color": "delete",
    "extract_nonzero_bbox": "crop",
    "crop_bbox": "crop",
    "crop_object_bbox": "crop",
    "translate": "translate",
    "translate_mask": "translate",
    "tile": "tile",
    "tile_pattern": "tile",
    "mask_tile_pattern": "tile",
    "fill": "fill",
    "resize_fill": "fill",
    "reflect": "reflect",
    "rotate": "rotate",
}


def canonical_edit_name(operator: str) -> str:
    return OPERATOR_TO_EDIT.get(operator, operator)


def script_signature(edits: list[PrimitiveEdit]) -> str:
    if not edits:
        return "unknown"
    return "->".join(edit.edit for edit in edits)


def next_edit_label(edits: list[PrimitiveEdit]) -> str:
    return edits[0].edit if edits else "unknown"
