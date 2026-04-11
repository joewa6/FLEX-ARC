"""
Teacher harvesting pipeline for FLEX-ARC (PLAN6_TEACHER).

External-teacher harvesting pipeline:
    task
    -> teacher-friendly serialization
    -> multi-source teacher candidate generation
    -> typed hypothesis normalization
    -> PLAN5/PLAN6 falsification shell
    -> survivor / near-survivor logging
    -> prior distillation
    -> later internal proposer imitation

Usage:
    from flex_arc.teacher import run_teacher_harvest, run_teacher_distill_from_config
"""
# Register all teacher adapters when the module is imported
from flex_arc.teacher import perspective_teacher  # noqa: F401
from flex_arc.teacher import program_teacher  # noqa: F401
from flex_arc.teacher import synthetic_teacher  # noqa: F401
from flex_arc.teacher import external_teacher  # noqa: F401

from flex_arc.teacher.canonicalize import canonicalize_teacher_candidates
from flex_arc.teacher.dedup import dedup_teacher_candidates
from flex_arc.teacher.novelty import score_teacher_candidate_novelty
from flex_arc.teacher.quota import rank_and_select_teacher_candidates
from flex_arc.teacher.registry import (
    build_teacher_stack,
    build_teacher_stack_including_synthetic,
    iter_enabled_teachers,
    list_registered_teachers,
)
from flex_arc.teacher.teacher_distill import run_teacher_distill, run_teacher_distill_from_config
from flex_arc.teacher.teacher_harvest import run_teacher_harvest
from flex_arc.teacher.teacher_runtime import collect_teacher_candidate_pairs, generate_teacher_candidates
from flex_arc.teacher.teacher_serialize import build_teacher_request

__all__ = [
    "run_teacher_harvest",
    "run_teacher_distill",
    "run_teacher_distill_from_config",
    "build_teacher_request",
    "collect_teacher_candidate_pairs",
    "generate_teacher_candidates",
    "canonicalize_teacher_candidates",
    "dedup_teacher_candidates",
    "score_teacher_candidate_novelty",
    "rank_and_select_teacher_candidates",
    "build_teacher_stack",
    "build_teacher_stack_including_synthetic",
    "iter_enabled_teachers",
    "list_registered_teachers",
]
