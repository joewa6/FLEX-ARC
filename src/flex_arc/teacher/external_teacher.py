from __future__ import annotations

from typing import Any

from flex_arc.teacher.external_adapter import ExternalTeacherAdapter
from flex_arc.teacher.registry import register_teacher
from flex_arc.teacher.types import TeacherHypothesis, TeacherRequest


@register_teacher("external_teacher")
class ExternalTeacher:
    def __init__(self, config: dict[str, Any]) -> None:
        self._adapter = ExternalTeacherAdapter(config)

    def name(self) -> str:
        return self._adapter.name()

    def is_available(self) -> bool:
        return self._adapter.is_available()

    def generate(self, request: TeacherRequest) -> list[TeacherHypothesis]:
        return self._adapter.generate(request)
