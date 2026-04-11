"""
Adapter for Teacher C: 1ytic/NVARC style synthetic data teacher.

This adapter generates synthetic weak-family tasks and their corresponding
hypotheses for training-time coverage expansion.

It is used ONLY for dataset growth / training, never for benchmark eval.
"""
from __future__ import annotations

import hashlib
import random
from typing import Any

from flex_arc.teacher.types import TeacherHypothesis, TeacherRequest

_WEAK_FAMILIES = [
    "crop_like",
    "recolor_like",
    "translate_like",
    "tile_like",
    "delete_or_isolate_like",
    "constant_fill_like",
]


class NvarcSyntheticAdapter:
    """
    Teacher C — synthetic weak-family task teacher.

    Generates typed hypotheses for the canonical weak families,
    creating diverse training signal to reduce histogram collapse.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self._config = config
        self._limit_per_family = int(config.get("weak_family_limit_per_family", 200))
        self._seed = int(config.get("seed", 0))

    def name(self) -> str:
        return "synthetic_teacher"

    def is_available(self) -> bool:
        return True

    def generate(self, request: TeacherRequest) -> list[TeacherHypothesis]:
        """Generate synthetic weak-family hypotheses for a request."""
        rng = random.Random(int(hashlib.md5(request.task_id.encode()).hexdigest(), 16) & 0xFFFFFFFF)
        family_hint = request.task_family_hint or request.weak_family_hint or "unknown"

        candidates: list[TeacherHypothesis] = []

        if family_hint in ("recolor_like", "unknown"):
            candidates.extend(self._synthetic_recolor(request, rng))

        if family_hint in ("crop_like", "unknown"):
            candidates.extend(self._synthetic_crop(request, rng))

        if family_hint in ("translate_like", "unknown"):
            candidates.extend(self._synthetic_translate(request, rng))

        if family_hint in ("tile_like", "unknown"):
            candidates.extend(self._synthetic_tile(request, rng))

        if family_hint in ("delete_or_isolate_like", "unknown"):
            candidates.extend(self._synthetic_delete(request, rng))

        if family_hint in ("constant_fill_like", "unknown"):
            candidates.extend(self._synthetic_constant_fill(request, rng))

        return candidates

    def _make_hyp_id(self, request: TeacherRequest, suffix: str) -> str:
        raw = f"{request.task_id}:{self.name()}:{suffix}"
        return hashlib.md5(raw.encode()).hexdigest()[:10]

    def _make_hyp(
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
        expected_output_shape_behavior: str = "same_shape",
        uses_object_correspondence: bool = False,
        uses_subset_selection: bool = False,
        uses_motif_extraction: bool = False,
        global_or_local: str = "global",
        notes: str = "",
    ) -> TeacherHypothesis:
        return TeacherHypothesis(
            source=self.name(),
            source_perspective="identity",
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
            raw_teacher_payload={"task_id": request.task_id, "synthetic_family": template_family},
        )

    def _synthetic_recolor(self, request: TeacherRequest, rng: random.Random) -> list[TeacherHypothesis]:
        """Propose recolor hypotheses by sampling color mappings."""
        colors = list(range(10))
        rng.shuffle(colors)
        mapping = {str(i): colors[i] for i in range(5) if i != colors[i]}
        if not mapping:
            return []
        return [
            self._make_hyp(
                request,
                suffix=f"synth_recolor_{hash(str(mapping))&0xFFFF}",
                template_type="global_color_permutation",
                template_family="recolor_like",
                operator="color_map",
                params={"mapping": mapping},
                binding_rule_type="static_params",
                binding_params={},
                confidence=0.55,
                notes="synthetic recolor hypothesis",
            )
        ]

    def _synthetic_crop(self, request: TeacherRequest, rng: random.Random) -> list[TeacherHypothesis]:
        """Propose crop to bounding box hypothesis."""
        background = rng.randint(0, 1)
        return [
            self._make_hyp(
                request,
                suffix=f"synth_crop_bg{background}",
                template_type="crop_salient_region",
                template_family="crop_like",
                operator="extract_nonzero_bbox",
                params={"background": background},
                binding_rule_type="selector:non_background_bbox",
                binding_params={"background": background},
                confidence=0.60,
                expected_output_shape_behavior="crop_salient",
                notes="synthetic crop bounding box",
            )
        ]

    def _synthetic_translate(self, request: TeacherRequest, rng: random.Random) -> list[TeacherHypothesis]:
        """Propose translate hypotheses with sampled offsets."""
        dr = rng.choice([-2, -1, 1, 2])
        dc = rng.choice([-2, -1, 0, 1, 2])
        background = rng.randint(0, 1)
        return [
            self._make_hyp(
                request,
                suffix=f"synth_translate_{dr}_{dc}",
                template_type="rigid_translation",
                template_family="translate_like",
                operator="translate_mask",
                params={"dr": dr, "dc": dc, "fill": background,
                        "selector": {"type": "component", "background": background}},
                binding_rule_type="selector:component",
                binding_params={"dr": dr, "dc": dc},
                confidence=0.52,
                uses_object_correspondence=True,
                uses_subset_selection=True,
                global_or_local="local",
                notes=f"synthetic translate ({dr},{dc})",
            )
        ]

    def _synthetic_tile(self, request: TeacherRequest, rng: random.Random) -> list[TeacherHypothesis]:
        """Propose tile hypotheses with sampled layouts."""
        rows = rng.randint(2, 4)
        cols = rng.randint(2, 4)
        return [
            self._make_hyp(
                request,
                suffix=f"synth_tile_{rows}x{cols}",
                template_type="motif_tile_fill",
                template_family="tile_like",
                operator="tile_pattern",
                params={"rows": rows, "cols": cols, "source_bbox": None},
                binding_rule_type="selector:source_bbox",
                binding_params={"rows": rows, "cols": cols},
                confidence=0.50,
                expected_output_shape_behavior="changes_shape",
                uses_motif_extraction=True,
                notes=f"synthetic tile {rows}x{cols}",
            )
        ]

    def _synthetic_delete(self, request: TeacherRequest, rng: random.Random) -> list[TeacherHypothesis]:
        """Propose delete_color hypotheses."""
        color = rng.randint(1, 9)
        background = 0
        return [
            self._make_hyp(
                request,
                suffix=f"synth_delete_{color}",
                template_type="object_delete",
                template_family="delete_or_isolate_like",
                operator="delete_color",
                params={"color": color, "fill": background},
                binding_rule_type="static_params",
                binding_params={},
                confidence=0.40,
                notes=f"synthetic delete color {color}",
            )
        ]

    def _synthetic_constant_fill(self, request: TeacherRequest, rng: random.Random) -> list[TeacherHypothesis]:
        """Propose constant fill hypotheses with sampled shapes and values."""
        height = rng.randint(2, 8)
        width = rng.randint(2, 8)
        value = rng.randint(0, 9)
        return [
            self._make_hyp(
                request,
                suffix=f"synth_fill_{height}x{width}_{value}",
                template_type="constant_fill",
                template_family="constant_fill_like",
                operator="resize_fill",
                params={"height": height, "width": width, "value": value},
                binding_rule_type="static_params",
                binding_params={},
                confidence=0.35,
                expected_output_shape_behavior="changes_shape",
                notes=f"synthetic constant fill {height}x{width} with {value}",
            )
        ]
