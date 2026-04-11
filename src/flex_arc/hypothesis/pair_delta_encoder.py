from __future__ import annotations

from collections import Counter
from typing import Any

from flex_arc.data.types import ArcPair, ArcTask, Grid
from flex_arc.perception.handcrafted import HandcraftedObjectProposer
from flex_arc.perception.summary import summarize_worlds
from flex_arc.traces.inference import bbox_for_cells, component_cells, infer_background
from flex_arc.hypothesis.types import PairDeltaRecord


def _shape(grid: Grid) -> tuple[int, int]:
    return len(grid), len(grid[0])


def _colors(grid: Grid) -> set[int]:
    return {value for row in grid for value in row}


def _non_background_bbox(grid: Grid, background: int) -> list[int] | None:
    cells = [(r, c) for r, row in enumerate(grid) for c, value in enumerate(row) if value != background]
    return list(bbox_for_cells(cells)) if cells else None


def _changed_fraction(inp: Grid, out: Grid | None) -> float:
    if out is None or _shape(inp) != _shape(out):
        return 0.0
    changed = sum(int(inp[r][c] != out[r][c]) for r, row in enumerate(inp) for c, _ in enumerate(row))
    return changed / max(1, len(inp) * len(inp[0]))


def _largest_component_signature(grid: Grid, background: int) -> dict[str, Any] | None:
    comps = component_cells(grid, background=background)
    if not comps:
        return None
    comp = max(comps, key=len)
    bbox = bbox_for_cells(comp)
    color = grid[comp[0][0]][comp[0][1]]
    return {"area": len(comp), "bbox": list(bbox), "color": int(color)}


def _translation_hint(inp: Grid, out: Grid | None, in_bg: int, out_bg: int) -> dict[str, int] | None:
    if out is None or _shape(inp) != _shape(out):
        return None
    src = _largest_component_signature(inp, in_bg)
    dst = _largest_component_signature(out, out_bg)
    if not src or not dst:
        return None
    if src["area"] != dst["area"] or src["color"] != dst["color"]:
        return None
    return {"dr": int(dst["bbox"][0] - src["bbox"][0]), "dc": int(dst["bbox"][1] - src["bbox"][1])}


def _tile_hint(inp: Grid, out: Grid | None, background: int) -> dict[str, int] | None:
    if out is None:
        return None
    in_h, in_w = _shape(inp)
    out_h, out_w = _shape(out)
    if out_h % in_h == 0 and out_w % in_w == 0 and (out_h, out_w) != (in_h, in_w):
        return {"rows": out_h // in_h, "cols": out_w // in_w, "source": "whole"}
    bbox = _non_background_bbox(inp, background)
    if bbox is None:
        return None
    bh, bw = bbox[2] - bbox[0], bbox[3] - bbox[1]
    if bh > 0 and bw > 0 and out_h % bh == 0 and out_w % bw == 0 and (out_h, out_w) != (bh, bw):
        return {"rows": out_h // bh, "cols": out_w // bw, "source": "non_background_bbox"}
    return None


def _crop_hint(inp: Grid, out: Grid | None, background: int) -> dict[str, Any] | None:
    if out is None:
        return None
    bbox = _non_background_bbox(inp, background)
    if bbox is None:
        return None
    out_shape = list(_shape(out))
    bbox_shape = [bbox[2] - bbox[0], bbox[3] - bbox[1]]
    return {
        "input_non_background_bbox": bbox,
        "bbox_shape_matches_output": bbox_shape == out_shape,
        "output_shape": out_shape,
    }


def encode_pair_delta(task: ArcTask, pair_index: int, pair: ArcPair, *, max_candidate_parses: int = 4) -> PairDeltaRecord:
    inp, out = pair.input, pair.output or pair.input
    in_bg = infer_background(inp)
    out_bg = infer_background(out)
    proposer = HandcraftedObjectProposer(max_candidate_parses=max_candidate_parses)
    parse_summary = summarize_worlds(task.task_id, proposer.propose(inp))[0]
    return PairDeltaRecord(
        task_id=task.task_id,
        pair_index=pair_index,
        input_shape=_shape(inp),
        output_shape=_shape(out),
        shape_delta=(len(out) - len(inp), len(out[0]) - len(inp[0])),
        same_shape=_shape(inp) == _shape(out),
        input_background=in_bg,
        output_background=out_bg,
        input_colors=sorted(_colors(inp)),
        output_colors=sorted(_colors(out)),
        added_colors=sorted(_colors(out) - _colors(inp)),
        removed_colors=sorted(_colors(inp) - _colors(out)),
        changed_fraction=_changed_fraction(inp, pair.output),
        input_component_count=len(component_cells(inp, background=in_bg)),
        output_component_count=len(component_cells(out, background=out_bg)),
        input_non_background_bbox=_non_background_bbox(inp, in_bg),
        output_non_background_bbox=_non_background_bbox(out, out_bg),
        translation_hint=_translation_hint(inp, pair.output, in_bg, out_bg),
        tile_hint=_tile_hint(inp, pair.output, in_bg),
        crop_hint=_crop_hint(inp, pair.output, in_bg),
        metadata={"parse_summary": parse_summary},
    )


def encode_task_deltas(task: ArcTask, *, max_candidate_parses: int = 4) -> list[PairDeltaRecord]:
    return [encode_pair_delta(task, idx, pair, max_candidate_parses=max_candidate_parses) for idx, pair in enumerate(task.train_pairs)]


def summarize_delta_set(deltas: list[PairDeltaRecord]) -> dict[str, Any]:
    flags = Counter()
    for delta in deltas:
        if delta.same_shape:
            flags["same_shape"] += 1
        if delta.added_colors or delta.removed_colors:
            flags["palette_change"] += 1
        if delta.crop_hint and delta.crop_hint.get("bbox_shape_matches_output"):
            flags["bbox_crop"] += 1
        if delta.tile_hint:
            flags["tile"] += 1
        if delta.translation_hint and (delta.translation_hint["dr"] or delta.translation_hint["dc"]):
            flags["translation"] += 1
    n = max(1, len(deltas))
    return {
        "pair_count": len(deltas),
        "same_shape_fraction": flags["same_shape"] / n,
        "palette_change_fraction": flags["palette_change"] / n,
        "bbox_crop_fraction": flags["bbox_crop"] / n,
        "tile_fraction": flags["tile"] / n,
        "translation_fraction": flags["translation"] / n,
    }
