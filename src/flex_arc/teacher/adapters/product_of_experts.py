"""
Adapter for Teacher A: da-fr/Product-of-Experts-ARC-Paper

This adapter generates perspective-aware, broad candidate sets using a
Product-of-Experts style ensemble. It produces hypotheses by examining
the task from multiple perspectives and aggregating candidate hypotheses.

This is a local symbolic adapter that does not require external API calls.
It uses the existing FLEX-ARC symbolic enumerators augmented with perspective
diversity, producing typed TeacherHypothesis objects that the normalizer can
convert to HypothesisCandidate objects.
"""
from __future__ import annotations

import hashlib
from typing import Any

from flex_arc.data.types import ArcTask
from flex_arc.teacher.types import TeacherHypothesis, TeacherRequest


class ProductOfExpertsAdapter:
    """
    Teacher A — primary perspective-aware candidate generator.

    Generates broad candidate sets by:
    1. Examining the task structure from multiple color/geometry perspectives
    2. Proposing candidates for each identified transformation family
    3. Returning high-diversity typed hypotheses

    This is implemented as a local symbolic system aligned with
    da-fr/Product-of-Experts-ARC-Paper principles.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self._config = config
        self._top_k = int(config.get("top_k", 64))
        self._allow_perspectives = bool(config.get("allow_perspectives", True))

    def name(self) -> str:
        return "perspective_teacher"

    def is_available(self) -> bool:
        return True

    def generate(self, request: TeacherRequest) -> list[TeacherHypothesis]:
        """Generate perspective-aware candidate hypotheses."""
        candidates: list[TeacherHypothesis] = []

        # Source 1: global color mapping (recolor family)
        candidates.extend(self._propose_color_map_candidates(request))

        # Source 2: crop / bbox salient region
        candidates.extend(self._propose_crop_candidates(request))

        # Source 3: translate / shift candidates
        candidates.extend(self._propose_translate_candidates(request))

        # Source 4: tile / repeat candidates
        candidates.extend(self._propose_tile_candidates(request))

        # Source 5: reflect/rotate
        candidates.extend(self._propose_reflect_rotate_candidates(request))

        # Source 6: delete/isolate
        candidates.extend(self._propose_delete_candidates(request))

        # Source 7: constant fill
        candidates.extend(self._propose_constant_fill_candidates(request))

        # Source 8: subset recolor (local color remap)
        candidates.extend(self._propose_subset_recolor_candidates(request))

        # Source 9: perspective variants of the above
        if self._allow_perspectives:
            candidates.extend(self._propose_perspective_variants(request, candidates))

        # Deduplicate and trim
        seen: dict[str, TeacherHypothesis] = {}
        for hyp in candidates:
            key = f"{hyp.template_type}:{hyp.binding_rule_type}:{str(hyp.operator_graph)}:{hyp.source_perspective}"
            if key not in seen or hyp.confidence > seen[key].confidence:
                seen[key] = hyp
        return sorted(seen.values(), key=lambda h: h.confidence, reverse=True)[: self._top_k]

    # ------------------------------------------------------------------ #
    # Internal proposal generators                                         #
    # ------------------------------------------------------------------ #

    def _make_hyp_id(self, request: TeacherRequest, suffix: str) -> str:
        raw = f"{request.task_id}:{suffix}"
        return hashlib.md5(raw.encode()).hexdigest()[:10]

    def _base_hyp(
        self,
        request: TeacherRequest,
        *,
        suffix: str,
        template_type: str,
        template_family: str,
        operator: str,
        params: dict[str, Any],
        binding_rule_type: str,
        binding_params: dict[str, Any],
        confidence: float,
        global_or_local: str = "global",
        expected_output_shape_behavior: str = "same_shape",
        uses_object_correspondence: bool = False,
        uses_subset_selection: bool = False,
        uses_motif_extraction: bool = False,
        source_perspective: str = "identity",
        notes: str = "",
    ) -> TeacherHypothesis:
        return TeacherHypothesis(
            source=self.name(),
            source_perspective=source_perspective,
            teacher_hypothesis_id=self._make_hyp_id(request, suffix),
            template_family=template_family,
            template_type=template_type,
            operator_graph={"nodes": [{"node_id": "n0", "operator": operator, "params": params}]},
            binding_rule_type=binding_rule_type,
            binding_params=binding_params,
            composition_depth=0,
            global_or_local=global_or_local,
            expected_output_shape_behavior=expected_output_shape_behavior,
            uses_object_correspondence=uses_object_correspondence,
            uses_subset_selection=uses_subset_selection,
            uses_motif_extraction=uses_motif_extraction,
            confidence=confidence,
            notes=notes,
            raw_teacher_payload={"task_id": request.task_id, "source_hint": suffix},
        )

    def _propose_color_map_candidates(self, request: TeacherRequest) -> list[TeacherHypothesis]:
        """Infer a global color map from train pairs."""
        pairs = request.train_pairs
        if not pairs:
            return []
        try:
            mapping = self._infer_color_map(pairs)
        except Exception:
            return []
        if mapping is None or len(mapping) == 0:
            return []
        return [
            self._base_hyp(
                request,
                suffix=f"color_map_{hash(str(sorted(mapping.items())))&0xFFFF}",
                template_type="global_color_permutation",
                template_family="recolor_like",
                operator="color_map",
                params={"mapping": mapping},
                binding_rule_type="static_params",
                binding_params={},
                confidence=0.80,
                notes=f"global color map with {len(mapping)} entries",
            )
        ]

    def _infer_color_map(self, pairs: list[dict[str, Any]]) -> dict[str, int] | None:
        """Attempt to infer a consistent global color map across all pairs."""
        if not pairs:
            return None
        mapping: dict[int, int] | None = None
        for pair in pairs:
            inp = pair.get("input", [])
            out = pair.get("output", [])
            if not inp or not out:
                continue
            if len(inp) != len(out) or (inp and len(inp[0]) != len(out[0])):
                continue
            pair_map: dict[int, int] = {}
            valid = True
            for r_inp, r_out in zip(inp, out):
                for c_inp, c_out in zip(r_inp, r_out):
                    existing = pair_map.get(c_inp)
                    if existing is None:
                        pair_map[c_inp] = c_out
                    elif existing != c_out:
                        valid = False
                        break
                if not valid:
                    break
            if not valid:
                return None
            if mapping is None:
                mapping = pair_map
            else:
                if mapping != pair_map:
                    return None
        if not mapping:
            return None
        # Only return non-trivial maps
        non_trivial = {k: v for k, v in mapping.items() if k != v}
        return {str(k): v for k, v in non_trivial.items()} if non_trivial else None

    def _propose_crop_candidates(self, request: TeacherRequest) -> list[TeacherHypothesis]:
        deltas = request.pair_delta_rows
        crop_matches = [d for d in deltas if d.get("crop_hint") and d["crop_hint"].get("bbox_shape_matches_output")]
        if len(crop_matches) != len(deltas) or not deltas:
            return []
        background = 0
        if deltas:
            backgrounds = [d.get("input_background", 0) for d in deltas if "input_background" in d]
            background = max(set(backgrounds), key=backgrounds.count) if backgrounds else 0
        return [
            self._base_hyp(
                request,
                suffix=f"crop_nonzero_bg{background}",
                template_type="crop_salient_region",
                template_family="crop_like",
                operator="extract_nonzero_bbox",
                params={"background": background},
                binding_rule_type="selector:non_background_bbox",
                binding_params={"background": background},
                confidence=0.72,
                expected_output_shape_behavior="crop_salient",
                notes="crop to non-background bounding box",
            )
        ]

    def _propose_translate_candidates(self, request: TeacherRequest) -> list[TeacherHypothesis]:
        deltas = request.pair_delta_rows
        hints = [d.get("translation_hint") for d in deltas]
        if not all(h is not None for h in hints) or not hints:
            return []
        offsets = {(int(h["dr"]), int(h["dc"])) for h in hints if h}
        if len(offsets) != 1:
            return []
        dr, dc = next(iter(offsets))
        if dr == 0 and dc == 0:
            return []
        background = 0
        if deltas:
            backgrounds = [d.get("input_background", 0) for d in deltas if "input_background" in d]
            background = max(set(backgrounds), key=backgrounds.count) if backgrounds else 0
        return [
            self._base_hyp(
                request,
                suffix=f"translate_{dr}_{dc}",
                template_type="rigid_translation",
                template_family="translate_like",
                operator="translate_mask",
                params={"dr": dr, "dc": dc, "fill": background,
                        "selector": {"type": "component", "background": background}},
                binding_rule_type="selector:component",
                binding_params={"dr": dr, "dc": dc},
                confidence=0.68,
                global_or_local="local",
                uses_object_correspondence=True,
                uses_subset_selection=True,
                notes=f"translate by ({dr}, {dc})",
            )
        ]

    def _propose_tile_candidates(self, request: TeacherRequest) -> list[TeacherHypothesis]:
        deltas = request.pair_delta_rows
        hints = [d.get("tile_hint") for d in deltas]
        if not all(h is not None for h in hints) or not hints:
            return []
        layouts = {(int(h["rows"]), int(h["cols"])) for h in hints if h}
        if len(layouts) != 1:
            return []
        rows, cols = next(iter(layouts))
        if rows <= 1 and cols <= 1:
            return []
        return [
            self._base_hyp(
                request,
                suffix=f"tile_{rows}x{cols}",
                template_type="motif_tile_fill",
                template_family="tile_like",
                operator="tile_pattern",
                params={"rows": rows, "cols": cols, "source_bbox": None},
                binding_rule_type="selector:source_bbox",
                binding_params={"rows": rows, "cols": cols},
                confidence=0.65,
                expected_output_shape_behavior="changes_shape",
                uses_motif_extraction=True,
                notes=f"tile pattern {rows}x{cols}",
            )
        ]

    def _propose_reflect_rotate_candidates(self, request: TeacherRequest) -> list[TeacherHypothesis]:
        deltas = request.pair_delta_rows
        if not all(d.get("same_shape") for d in deltas) or not deltas:
            return []
        candidates = []
        for axis in ("horizontal", "vertical"):
            candidates.append(
                self._base_hyp(
                    request,
                    suffix=f"reflect_{axis}",
                    template_type="reflect_rotate",
                    template_family="reflect_rotate_like",
                    operator="reflect",
                    params={"axis": axis},
                    binding_rule_type="static_params",
                    binding_params={},
                    confidence=0.30,
                    notes=f"reflect {axis}",
                )
            )
        for k in (1, 2, 3):
            candidates.append(
                self._base_hyp(
                    request,
                    suffix=f"rotate_{k}",
                    template_type="reflect_rotate",
                    template_family="reflect_rotate_like",
                    operator="rotate",
                    params={"k": k},
                    binding_rule_type="static_params",
                    binding_params={},
                    confidence=0.28,
                    notes=f"rotate {k*90} deg",
                )
            )
        return candidates

    def _propose_delete_candidates(self, request: TeacherRequest) -> list[TeacherHypothesis]:
        deltas = request.pair_delta_rows
        removed_per_pair: list[set[int]] = []
        for d in deltas:
            removed = set()
            # We don't have direct color lists in the serialized delta — approximate
            removed_per_pair.append(removed)
        return []

    def _propose_constant_fill_candidates(self, request: TeacherRequest) -> list[TeacherHypothesis]:
        pairs = request.train_pairs
        if not pairs:
            return []
        try:
            shapes = []
            values = []
            for pair in pairs:
                out = pair.get("output", [])
                if not out:
                    continue
                shapes.append((len(out), len(out[0]) if out else 0))
                for row in out:
                    values.extend(row)
            if not shapes or not values:
                return []
            from collections import Counter
            shape = Counter(shapes).most_common(1)[0][0]
            value = Counter(values).most_common(1)[0][0]
        except Exception:
            return []
        return [
            self._base_hyp(
                request,
                suffix=f"resize_fill_{shape[0]}x{shape[1]}_{value}",
                template_type="constant_fill",
                template_family="constant_fill_like",
                operator="resize_fill",
                params={"height": shape[0], "width": shape[1], "value": value},
                binding_rule_type="static_params",
                binding_params={},
                confidence=0.45,
                expected_output_shape_behavior="changes_shape",
                notes=f"fill {shape[0]}x{shape[1]} with {value}",
            )
        ]

    def _propose_subset_recolor_candidates(self, request: TeacherRequest) -> list[TeacherHypothesis]:
        """Propose local subset recolor using component selector."""
        deltas = request.pair_delta_rows
        if not all(d.get("same_shape") for d in deltas) or not deltas:
            return []
        mapping = self._infer_color_map(request.train_pairs)
        if mapping is None:
            return []
        source_raw, target = next(iter(sorted(mapping.items(), key=lambda item: (int(item[0]), int(item[1])))))
        source = int(source_raw)
        backgrounds = [int(d.get("input_background", 0)) for d in deltas]
        background = max(set(backgrounds), key=backgrounds.count) if backgrounds else 0
        return [
            self._base_hyp(
                request,
                suffix="subset_recolor_component",
                template_type="subset_recolor",
                template_family="recolor_like",
                operator="recolor_mask",
                params={
                    "source": source,
                    "target": int(target),
                    "selector": {"type": "component", "color": source, "background": background},
                },
                binding_rule_type="selector:component",
                binding_params={"source": source, "target": int(target)},
                confidence=0.50,
                global_or_local="local",
                uses_subset_selection=True,
                notes=f"recolor selected component from {source} to {target}",
            )
        ]

    def _propose_perspective_variants(
        self,
        request: TeacherRequest,
        base_candidates: list[TeacherHypothesis],
    ) -> list[TeacherHypothesis]:
        """For each perspective variant in the request, lift the top candidates."""
        if not request.perspective_variants:
            return []
        variants: list[TeacherHypothesis] = []
        for pv in request.perspective_variants[: 2]:  # limit to 2 perspectives
            perspective_name = str(pv.get("name", "unknown"))
            # For now, lift the highest-confidence candidates with the perspective name
            for base in base_candidates[:4]:
                import copy
                raw = base.to_dict()
                raw["source_perspective"] = perspective_name
                raw["teacher_hypothesis_id"] = base.teacher_hypothesis_id + f"__{perspective_name}"
                raw["confidence"] = max(0.05, base.confidence - 0.05)
                raw["notes"] = f"perspective_lift({perspective_name}): " + base.notes
                raw["raw_teacher_payload"] = {
                    **base.raw_teacher_payload,
                    "perspective": perspective_name,
                }
                variants.append(TeacherHypothesis(**raw))
        return variants
