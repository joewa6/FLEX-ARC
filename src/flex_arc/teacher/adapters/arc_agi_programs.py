"""
Adapter for Teacher B: epang080516/arc_agi

This adapter generates multi-step program chains and library-style hypothesis
proposals. It focuses on:
- Multi-step compositions (chain of operators)
- Reusable fragments and program motifs
- Library-like hypothesis proposals

This is a local symbolic adapter that does not require external API calls.
It enumerates program-chain hypotheses aligned with epang080516/arc_agi
principles: systematic composition of primitive operations into programs.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from typing import Any

from flex_arc.teacher.types import TeacherHypothesis, TeacherRequest


class ArcAgiProgramsAdapter:
    """
    Teacher B — program/library chain teacher.

    Generates multi-step compositions and reusable fragments.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self._config = config
        self._top_k = int(config.get("top_k", 48))
        self._allow_library_candidates = bool(config.get("allow_library_candidates", True))

    def name(self) -> str:
        return "program_teacher"

    def is_available(self) -> bool:
        return True

    def generate(self, request: TeacherRequest) -> list[TeacherHypothesis]:
        """Generate multi-step program chain hypotheses."""
        candidates: list[TeacherHypothesis] = []

        # Source 1: crop then recolor
        candidates.extend(self._propose_crop_then_recolor(request))

        # Source 2: recolor then crop
        candidates.extend(self._propose_recolor_then_crop(request))

        # Source 3: crop then tile
        candidates.extend(self._propose_crop_then_tile(request))

        # Source 4: translate then recolor
        candidates.extend(self._propose_translate_then_recolor(request))

        # Source 5: delete then crop
        candidates.extend(self._propose_delete_then_crop(request))

        # Source 6: multi-recolor sequences
        candidates.extend(self._propose_multi_recolor(request))

        # Trim to budget
        seen: dict[str, TeacherHypothesis] = {}
        for hyp in candidates:
            key = f"{hyp.template_type}:{hyp.binding_rule_type}:{str(hyp.operator_graph)}:{hyp.source_perspective}"
            if key not in seen or hyp.confidence > seen[key].confidence:
                seen[key] = hyp
        return sorted(seen.values(), key=lambda h: h.confidence, reverse=True)[: self._top_k]

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    def _make_hyp_id(self, request: TeacherRequest, suffix: str) -> str:
        raw = f"{request.task_id}:{self.name()}:{suffix}"
        return hashlib.md5(raw.encode()).hexdigest()[:10]

    def _multi_node_hyp(
        self,
        request: TeacherRequest,
        *,
        suffix: str,
        template_type: str,
        template_family: str,
        nodes: list[dict[str, Any]],
        binding_rule_type: str,
        binding_params: dict[str, Any],
        confidence: float,
        expected_output_shape_behavior: str = "same_shape",
        uses_object_correspondence: bool = False,
        uses_subset_selection: bool = False,
        uses_motif_extraction: bool = False,
        global_or_local: str = "global",
        notes: str = "",
    ) -> TeacherHypothesis:
        depth = max(0, len(nodes) - 1)
        return TeacherHypothesis(
            source=self.name(),
            source_perspective="identity",
            teacher_hypothesis_id=self._make_hyp_id(request, suffix),
            template_family=template_family,
            template_type=template_type,
            operator_graph={"nodes": nodes},
            binding_rule_type=binding_rule_type,
            binding_params=binding_params,
            composition_depth=depth,
            global_or_local=global_or_local,
            expected_output_shape_behavior=expected_output_shape_behavior,
            uses_object_correspondence=uses_object_correspondence,
            uses_subset_selection=uses_subset_selection,
            uses_motif_extraction=uses_motif_extraction,
            confidence=confidence,
            notes=notes,
            raw_teacher_payload={"task_id": request.task_id, "chain_source": suffix},
        )

    def _infer_color_map_simple(self, pairs: list[dict[str, Any]]) -> dict[str, int] | None:
        """Infer global color map."""
        if not pairs:
            return None
        mapping: dict[int, int] | None = None
        for pair in pairs:
            inp = pair.get("input", [])
            out = pair.get("output", [])
            if not inp or not out or len(inp) != len(out):
                continue
            pair_map: dict[int, int] = {}
            valid = True
            for r_inp, r_out in zip(inp, out):
                if len(r_inp) != len(r_out):
                    valid = False
                    break
                for ci, co in zip(r_inp, r_out):
                    existing = pair_map.get(ci)
                    if existing is None:
                        pair_map[ci] = co
                    elif existing != co:
                        valid = False
                        break
                if not valid:
                    break
            if not valid:
                return None
            if mapping is None:
                mapping = pair_map
            elif mapping != pair_map:
                return None
        if not mapping:
            return None
        non_trivial = {k: v for k, v in mapping.items() if k != v}
        return {str(k): v for k, v in non_trivial.items()} if non_trivial else None

    def _get_background(self, deltas: list[dict[str, Any]]) -> int:
        if not deltas:
            return 0
        backgrounds = [d.get("input_background", 0) for d in deltas if "input_background" in d]
        return Counter(backgrounds).most_common(1)[0][0] if backgrounds else 0

    # ------------------------------------------------------------------ #
    # Program chain proposers                                              #
    # ------------------------------------------------------------------ #

    def _propose_crop_then_recolor(self, request: TeacherRequest) -> list[TeacherHypothesis]:
        """crop → color_map composition."""
        mapping = self._infer_color_map_simple(request.train_pairs)
        if mapping is None:
            return []
        deltas = request.pair_delta_rows
        crop_matches = [d for d in deltas if d.get("crop_hint") and d["crop_hint"].get("bbox_shape_matches_output")]
        if len(crop_matches) != len(deltas) or not deltas:
            return []
        background = self._get_background(deltas)
        return [
            self._multi_node_hyp(
                request,
                suffix="crop_then_recolor",
                template_type="two_step_composition",
                template_family="composition_like",
                nodes=[
                    {"node_id": "n0", "operator": "extract_nonzero_bbox", "params": {"background": background}},
                    {"node_id": "n1", "operator": "color_map", "params": {"mapping": mapping}},
                ],
                binding_rule_type="static_params",
                binding_params={},
                confidence=0.42,
                expected_output_shape_behavior="crop_salient",
                notes="crop then apply color map",
            )
        ]

    def _propose_recolor_then_crop(self, request: TeacherRequest) -> list[TeacherHypothesis]:
        """color_map → crop composition."""
        mapping = self._infer_color_map_simple(request.train_pairs)
        if mapping is None:
            return []
        deltas = request.pair_delta_rows
        crop_matches = [d for d in deltas if d.get("crop_hint") and d["crop_hint"].get("bbox_shape_matches_output")]
        if len(crop_matches) != len(deltas) or not deltas:
            return []
        background = self._get_background(deltas)
        return [
            self._multi_node_hyp(
                request,
                suffix="recolor_then_crop",
                template_type="two_step_composition",
                template_family="composition_like",
                nodes=[
                    {"node_id": "n0", "operator": "color_map", "params": {"mapping": mapping}},
                    {"node_id": "n1", "operator": "extract_nonzero_bbox", "params": {"background": background}},
                ],
                binding_rule_type="static_params",
                binding_params={},
                confidence=0.38,
                expected_output_shape_behavior="crop_salient",
                notes="recolor then crop",
            )
        ]

    def _propose_crop_then_tile(self, request: TeacherRequest) -> list[TeacherHypothesis]:
        """crop → tile composition."""
        deltas = request.pair_delta_rows
        tile_hints = [d.get("tile_hint") for d in deltas]
        if not all(h is not None for h in tile_hints) or not tile_hints:
            return []
        layouts = {(int(h["rows"]), int(h["cols"])) for h in tile_hints if h}
        if len(layouts) != 1:
            return []
        rows, cols = next(iter(layouts))
        background = self._get_background(deltas)
        return [
            self._multi_node_hyp(
                request,
                suffix=f"crop_then_tile_{rows}x{cols}",
                template_type="two_step_composition",
                template_family="composition_like",
                nodes=[
                    {"node_id": "n0", "operator": "extract_nonzero_bbox", "params": {"background": background}},
                    {"node_id": "n1", "operator": "tile_pattern", "params": {"rows": rows, "cols": cols, "source_bbox": None}},
                ],
                binding_rule_type="static_params",
                binding_params={},
                confidence=0.40,
                expected_output_shape_behavior="changes_shape",
                uses_motif_extraction=True,
                notes=f"crop then tile {rows}x{cols}",
            )
        ]

    def _propose_translate_then_recolor(self, request: TeacherRequest) -> list[TeacherHypothesis]:
        """translate → color_map composition."""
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
        mapping = self._infer_color_map_simple(request.train_pairs)
        if mapping is None:
            return []
        background = self._get_background(deltas)
        return [
            self._multi_node_hyp(
                request,
                suffix=f"translate_then_recolor_{dr}_{dc}",
                template_type="two_step_composition",
                template_family="composition_like",
                nodes=[
                    {"node_id": "n0", "operator": "translate_mask",
                     "params": {"dr": dr, "dc": dc, "fill": background,
                                "selector": {"type": "component", "background": background}}},
                    {"node_id": "n1", "operator": "color_map", "params": {"mapping": mapping}},
                ],
                binding_rule_type="selector:component",
                binding_params={"dr": dr, "dc": dc},
                confidence=0.35,
                uses_object_correspondence=True,
                uses_subset_selection=True,
                global_or_local="local",
                notes=f"translate ({dr},{dc}) then recolor",
            )
        ]

    def _propose_delete_then_crop(self, request: TeacherRequest) -> list[TeacherHypothesis]:
        """delete_color → crop composition — useful for isolate-then-crop."""
        deltas = request.pair_delta_rows
        crop_matches = [d for d in deltas if d.get("crop_hint") and d["crop_hint"].get("bbox_shape_matches_output")]
        if not crop_matches:
            return []
        background = self._get_background(deltas)
        # Guess a color to delete: background itself or 0
        delete_color = (background + 1) % 10
        return [
            self._multi_node_hyp(
                request,
                suffix=f"delete_{delete_color}_then_crop",
                template_type="two_step_composition",
                template_family="composition_like",
                nodes=[
                    {"node_id": "n0", "operator": "delete_color",
                     "params": {"color": delete_color, "fill": background}},
                    {"node_id": "n1", "operator": "extract_nonzero_bbox", "params": {"background": background}},
                ],
                binding_rule_type="static_params",
                binding_params={},
                confidence=0.28,
                expected_output_shape_behavior="crop_salient",
                notes=f"delete color {delete_color} then crop",
            )
        ]

    def _propose_multi_recolor(self, request: TeacherRequest) -> list[TeacherHypothesis]:
        """Propose color_map compositions with additional local recolor steps."""
        mapping = self._infer_color_map_simple(request.train_pairs)
        if mapping is None or len(mapping) < 2:
            return []
        # Propose: identity → color_map (single step, but tagged as library)
        return [
            self._multi_node_hyp(
                request,
                suffix="library_global_color_map",
                template_type="global_color_permutation",
                template_family="recolor_like",
                nodes=[
                    {"node_id": "n0", "operator": "color_map", "params": {"mapping": mapping}},
                ],
                binding_rule_type="static_params",
                binding_params={},
                confidence=0.75,
                notes="library: global color map",
            )
        ]
