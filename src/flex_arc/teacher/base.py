from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from flex_arc.teacher.types import TeacherHypothesis, TeacherRequest


@runtime_checkable
class TeacherAdapter(Protocol):
    """Protocol that all teacher adapters must satisfy."""

    def name(self) -> str:
        """Unique identifier for this teacher source."""
        ...

    def generate(self, request: TeacherRequest) -> list[TeacherHypothesis]:
        """
        Generate candidate hypotheses for the given teacher request.

        Args:
            request: Canonical teacher request with task context and budget.

        Returns:
            List of normalized teacher hypotheses (may be empty).
        """
        ...

    def is_available(self) -> bool:
        """Return True if this adapter can be used (e.g. dependencies available)."""
        ...
