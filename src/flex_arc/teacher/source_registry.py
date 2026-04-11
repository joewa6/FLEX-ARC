from __future__ import annotations

from typing import Any


_EXTERNAL_SOURCES = frozenset({"external_teacher"})
_SYNTHETIC_SOURCES = frozenset({"synthetic_teacher"})


def teacher_source_kind(source_name: str, config: dict[str, Any] | None = None) -> str:
    if source_name in _EXTERNAL_SOURCES:
        return "external"
    if source_name in _SYNTHETIC_SOURCES:
        return "synthetic"
    teacher_cfg = (config or {}).get("teacher", {})
    external_sources = set(teacher_cfg.get("external_sources", []))
    if source_name in external_sources:
        return "external"
    return "symbolic"
