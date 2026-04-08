from __future__ import annotations

from flex_arc.operators import library
from flex_arc.operators.types import Operator, OperatorSpec


def default_operator_registry() -> dict[str, Operator]:
    specs = {
        "copy": (library.copy_grid, {}),
        "recolor": (library.recolor, {"source": "int", "target": "int"}),
        "recolor_mask": (library.recolor_mask, {"source": "int|None", "target": "int", "selector": "dict"}),
        "color_map": (library.color_map, {"mapping": "dict[int,int]"}),
        "translate": (library.translate, {"dr": "int", "dc": "int", "fill": "int"}),
        "translate_mask": (library.translate_mask, {"selector": "dict", "dr": "int", "dc": "int", "fill": "int"}),
        "reflect": (library.reflect, {"axis": "horizontal|vertical"}),
        "rotate": (library.rotate, {"k": "int"}),
        "delete_color": (library.delete_color, {"color": "int", "fill": "int"}),
        "fill": (library.fill, {"value": "int"}),
        "resize_fill": (library.resize_fill, {"height": "int", "width": "int", "value": "int"}),
        "crop_bbox": (library.crop_bbox, {"bbox": "(r0,c0,r1,c1)"}),
        "crop_object_bbox": (library.crop_object_bbox, {"selector": "dict", "margin": "int|tuple", "background": "int"}),
        "extract_nonzero_bbox": (library.extract_nonzero_bbox, {"background": "int"}),
        "tile": (library.tile, {"rows": "int", "cols": "int"}),
        "tile_pattern": (library.tile_pattern, {"source_bbox": "bbox|None", "rows": "int", "cols": "int"}),
        "mask_tile_pattern": (library.mask_tile_pattern, {"source_bbox": "bbox|None", "background": "int"}),
    }
    return {
        name: Operator(OperatorSpec(name, ["grid"], "grid", schema), fn)
        for name, (fn, schema) in specs.items()
    }
