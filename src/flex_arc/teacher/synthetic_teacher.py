"""
Synthetic teacher — weak-family synthetic data teacher (Teacher C).

Wraps NvarcSyntheticAdapter and registers it in the teacher registry.
"""
from __future__ import annotations

from typing import Any

from flex_arc.teacher.adapters.nvarc_synthetic import NvarcSyntheticAdapter
from flex_arc.teacher.registry import register_teacher
from flex_arc.teacher.types import TeacherHypothesis, TeacherRequest


@register_teacher("synthetic_teacher")
class SyntheticTeacher(NvarcSyntheticAdapter):
    """
    Teacher C: synthetic weak-family task teacher.

    Primary use:
    - synthetic task generation for training
    - weak-family analogues to expand dataset coverage
    - training-time only (not benchmark eval)
    """

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)

    def name(self) -> str:
        return "synthetic_teacher"
