"""
Program teacher — multi-step program chain teacher (Teacher B).

Wraps ArcAgiProgramsAdapter and registers it in the teacher registry.
"""
from __future__ import annotations

from typing import Any

from flex_arc.teacher.adapters.arc_agi_programs import ArcAgiProgramsAdapter
from flex_arc.teacher.registry import register_teacher
from flex_arc.teacher.types import TeacherHypothesis, TeacherRequest


@register_teacher("program_teacher")
class ProgramTeacher(ArcAgiProgramsAdapter):
    """
    Teacher B: program/library chain teacher.

    Primary use:
    - multi-step program chains
    - reusable fragments and program motifs
    - library-like hypothesis proposals
    """

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)

    def name(self) -> str:
        return "program_teacher"
