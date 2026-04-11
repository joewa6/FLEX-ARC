"""
Perspective teacher — primary high-throughput candidate generator (Teacher A).

Wraps ProductOfExpertsAdapter and registers it in the teacher registry.
"""
from __future__ import annotations

from typing import Any

from flex_arc.teacher.adapters.product_of_experts import ProductOfExpertsAdapter
from flex_arc.teacher.registry import register_teacher
from flex_arc.teacher.types import TeacherHypothesis, TeacherRequest


@register_teacher("perspective_teacher")
class PerspectiveTeacher(ProductOfExpertsAdapter):
    """
    Teacher A: perspective-aware, high-throughput candidate generator.

    Primary use:
    - broad task-level candidate generation
    - perspective-expanded proposals
    - first source for diverse candidate sets
    """

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)

    def name(self) -> str:
        return "perspective_teacher"
