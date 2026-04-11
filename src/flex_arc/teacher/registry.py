from __future__ import annotations

from typing import Any

from flex_arc.teacher.base import TeacherAdapter


_TEACHER_REGISTRY: dict[str, type] = {}


def register_teacher(name: str):
    """Decorator to register a teacher adapter class under a given name."""
    def decorator(cls):
        _TEACHER_REGISTRY[name] = cls
        return cls
    return decorator


def build_teacher_stack(config: dict[str, Any]) -> list[TeacherAdapter]:
    """
    Instantiate all enabled teacher adapters from config.

    Teacher config shape:
        teacher:
          enabled_sources: [perspective_teacher, program_teacher]
          synthetic_sources: [synthetic_teacher]
          perspective_teacher:
            enabled: true
            top_k: 64
          ...
    """
    teacher_cfg = config.get("teacher", {})
    enabled_sources = list(teacher_cfg.get("enabled_sources", []))
    synthetic_sources = list(teacher_cfg.get("synthetic_sources", []))
    include_synthetic = bool(config.get("hypothesis", {}).get("synthetic_teacher_for_training_only", True))
    # Only include synthetic sources when explicitly requested
    if include_synthetic:
        sources = enabled_sources
    else:
        sources = enabled_sources + synthetic_sources

    adapters: list[TeacherAdapter] = []
    for source_name in sources:
        source_cfg = teacher_cfg.get(source_name, {})
        if not bool(source_cfg.get("enabled", True)):
            continue
        cls = _TEACHER_REGISTRY.get(source_name)
        if cls is None:
            continue
        adapter = cls(source_cfg)
        if adapter.is_available():
            adapters.append(adapter)
    return adapters


def build_teacher_stack_including_synthetic(config: dict[str, Any]) -> list[TeacherAdapter]:
    """Build teacher stack including synthetic sources (for dataset generation)."""
    teacher_cfg = config.get("teacher", {})
    enabled_sources = list(teacher_cfg.get("enabled_sources", []))
    synthetic_sources = list(teacher_cfg.get("synthetic_sources", []))
    all_sources = enabled_sources + synthetic_sources

    adapters: list[TeacherAdapter] = []
    for source_name in all_sources:
        source_cfg = teacher_cfg.get(source_name, {})
        if not bool(source_cfg.get("enabled", True)):
            continue
        cls = _TEACHER_REGISTRY.get(source_name)
        if cls is None:
            continue
        adapter = cls(source_cfg)
        if adapter.is_available():
            adapters.append(adapter)
    return adapters


def iter_enabled_teachers(config: dict[str, Any]):
    """Yield enabled teachers from default stack (no synthetic)."""
    yield from build_teacher_stack(config)


def list_registered_teachers() -> list[str]:
    """Return names of all registered teacher adapters."""
    return sorted(_TEACHER_REGISTRY.keys())
