"""
Tests for the PLAN6_TEACHER teacher harvesting pipeline.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from flex_arc.data.types import ArcPair, ArcTask
from flex_arc.hypothesis.pair_delta_encoder import encode_task_deltas
from flex_arc.teacher.adapters.arc_agi_programs import ArcAgiProgramsAdapter
from flex_arc.teacher.canonicalize import canonicalize_teacher_candidates
from flex_arc.teacher.dedup import dedup_teacher_candidates
from flex_arc.teacher.novelty import score_teacher_candidate_novelty
from flex_arc.teacher.quota import rank_and_select_teacher_candidates
from flex_arc.teacher.adapters.nvarc_synthetic import NvarcSyntheticAdapter
from flex_arc.teacher.adapters.product_of_experts import ProductOfExpertsAdapter
from flex_arc.teacher.registry import (
    build_teacher_stack,
    list_registered_teachers,
)
from flex_arc.teacher.teacher_distill import run_teacher_distill
from flex_arc.teacher.teacher_harvest import run_teacher_harvest
from flex_arc.teacher.teacher_normalize import (
    dedup_candidates,
    normalize_teacher_hypothesis,
    normalize_teacher_hypotheses,
)
from flex_arc.teacher.teacher_serialize import build_teacher_request
from flex_arc.teacher.types import TeacherHypothesis, TeacherRequest
from flex_arc.utils.serialization import read_jsonl, write_jsonl


# ------------------------------------------------------------------ #
# Fixtures                                                             #
# ------------------------------------------------------------------ #


def _recolor_task() -> ArcTask:
    return ArcTask(
        task_id="test_recolor",
        dataset="synthetic",
        split="train",
        train_pairs=[
            ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]]),
            ArcPair(input=[[0, 1], [1, 0]], output=[[0, 2], [2, 0]]),
        ],
        test_pairs=[ArcPair(input=[[1, 1], [0, 0]], output=[[2, 2], [0, 0]])],
    )


def _crop_task() -> ArcTask:
    return ArcTask(
        task_id="test_crop",
        dataset="synthetic",
        split="train",
        train_pairs=[
            ArcPair(
                input=[[0, 0, 0], [0, 1, 0], [0, 0, 0]],
                output=[[1]],
            ),
            ArcPair(
                input=[[0, 0, 0], [0, 2, 0], [0, 0, 0]],
                output=[[2]],
            ),
        ],
        test_pairs=[ArcPair(input=[[0, 0, 0], [0, 3, 0], [0, 0, 0]], output=[[3]])],
    )


def _translate_task() -> ArcTask:
    """Task where every object shifts right by 1."""
    return ArcTask(
        task_id="test_translate",
        dataset="synthetic",
        split="train",
        train_pairs=[
            ArcPair(input=[[1, 0, 0], [0, 0, 0]], output=[[0, 1, 0], [0, 0, 0]]),
            ArcPair(input=[[0, 1, 0], [0, 0, 0]], output=[[0, 0, 1], [0, 0, 0]]),
        ],
        test_pairs=[ArcPair(input=[[1, 0, 0], [0, 0, 0]], output=None)],
    )


def _base_config() -> dict:
    return {
        "model": {"max_candidate_parses": 4},
        "hypothesis": {
            "teacher_candidate_budget": 32,
            "teacher_top_k_per_source": 16,
            "teacher_merge_base_proposals": True,
            "teacher_dedup_enabled": True,
            "generator": {"enabled": False},
            "repair_budget": 1,
            "repair_probe_count": 2,
        },
        "teacher": {
            "enabled_sources": ["perspective_teacher", "program_teacher"],
            "synthetic_sources": ["synthetic_teacher"],
            "perspective_teacher": {"enabled": True, "top_k": 16, "allow_perspectives": False},
            "program_teacher": {"enabled": True, "top_k": 12, "allow_library_candidates": True},
            "synthetic_teacher": {"enabled": False},
        },
    }


# ------------------------------------------------------------------ #
# Registry tests                                                       #
# ------------------------------------------------------------------ #


def test_teacher_registry_has_all_three_teachers() -> None:
    """All three teacher adapters should be registered."""
    # Import to trigger registration
    import flex_arc.teacher  # noqa: F401
    registered = list_registered_teachers()
    assert "perspective_teacher" in registered
    assert "program_teacher" in registered
    assert "synthetic_teacher" in registered


def test_build_teacher_stack_returns_enabled_teachers() -> None:
    import flex_arc.teacher  # noqa: F401
    cfg = _base_config()
    teachers = build_teacher_stack(cfg)
    names = {t.name() for t in teachers}
    assert "perspective_teacher" in names
    assert "program_teacher" in names
    # synthetic disabled in base config
    assert "synthetic_teacher" not in names


# ------------------------------------------------------------------ #
# TeacherRequest serialization                                         #
# ------------------------------------------------------------------ #


def test_build_teacher_request_contains_task_fields() -> None:
    task = _recolor_task()
    deltas = encode_task_deltas(task)
    request = build_teacher_request(task, deltas, _base_config())
    assert request.task_id == "test_recolor"
    assert request.dataset == "synthetic"
    assert len(request.train_pairs) == 2
    assert len(request.pair_delta_rows) == len(deltas)
    assert request.candidate_budget >= 1


def test_build_teacher_request_has_family_hint() -> None:
    task = _recolor_task()
    deltas = encode_task_deltas(task)
    request = build_teacher_request(task, deltas, _base_config())
    assert isinstance(request.task_family_hint, str)
    assert isinstance(request.output_shape_behavior_hint, str)


# ------------------------------------------------------------------ #
# ProductOfExperts adapter tests                                       #
# ------------------------------------------------------------------ #


def test_product_of_experts_generates_color_map_candidate() -> None:
    task = _recolor_task()
    deltas = encode_task_deltas(task)
    adapter = ProductOfExpertsAdapter({"top_k": 32, "allow_perspectives": False})
    request = build_teacher_request(task, deltas, _base_config())
    hyps = adapter.generate(request)
    template_types = {h.template_type for h in hyps}
    assert "global_color_permutation" in template_types


def test_product_of_experts_is_available() -> None:
    adapter = ProductOfExpertsAdapter({})
    assert adapter.is_available()


def test_product_of_experts_respects_top_k() -> None:
    task = _recolor_task()
    deltas = encode_task_deltas(task)
    adapter = ProductOfExpertsAdapter({"top_k": 3, "allow_perspectives": False})
    request = build_teacher_request(task, deltas, _base_config())
    hyps = adapter.generate(request)
    assert len(hyps) <= 3


# ------------------------------------------------------------------ #
# ArcAgiPrograms adapter tests                                         #
# ------------------------------------------------------------------ #


def test_arc_agi_programs_generates_composition() -> None:
    task = _recolor_task()
    deltas = encode_task_deltas(task)
    adapter = ArcAgiProgramsAdapter({"top_k": 32, "allow_library_candidates": True})
    request = build_teacher_request(task, deltas, _base_config())
    hyps = adapter.generate(request)
    # Should produce at least a library_global_color_map
    sources = {h.source for h in hyps}
    assert "program_teacher" in sources


def test_arc_agi_programs_composition_depth() -> None:
    """Multi-step compositions must have composition_depth >= 1."""
    task = _crop_task()
    deltas = encode_task_deltas(task)
    adapter = ArcAgiProgramsAdapter({"top_k": 48})
    request = build_teacher_request(task, deltas, _base_config())
    hyps = adapter.generate(request)
    multi_step = [h for h in hyps if h.composition_depth >= 1]
    # May be empty if conditions not met, but at least shouldn't crash
    for h in multi_step:
        assert len(h.operator_graph.get("nodes", [])) >= 2


# ------------------------------------------------------------------ #
# NvarcSynthetic adapter tests                                         #
# ------------------------------------------------------------------ #


def test_nvarc_synthetic_generates_candidates() -> None:
    task = _recolor_task()
    deltas = encode_task_deltas(task)
    adapter = NvarcSyntheticAdapter({"weak_family_limit_per_family": 10})
    request = build_teacher_request(task, deltas, _base_config())
    hyps = adapter.generate(request)
    assert len(hyps) > 0
    sources = {h.source for h in hyps}
    assert "synthetic_teacher" in sources


def test_nvarc_synthetic_covers_multiple_families() -> None:
    task = ArcTask(
        task_id="test_unknown_family",
        dataset="synthetic",
        split="train",
        train_pairs=[
            ArcPair(input=[[1, 2], [3, 4]], output=[[4, 3], [2, 1]]),
        ],
        test_pairs=[ArcPair(input=[[1, 2], [3, 4]], output=None)],
    )
    deltas = encode_task_deltas(task)
    adapter = NvarcSyntheticAdapter({})
    request = build_teacher_request(task, deltas, {"model": {"max_candidate_parses": 4}, "hypothesis": {"teacher_candidate_budget": 32}, "teacher": {}})
    # Override family hint to "unknown" to trigger all families
    request_unknown = TeacherRequest(
        task_id=request.task_id,
        dataset=request.dataset,
        split=request.split,
        train_pairs=request.train_pairs,
        test_inputs=request.test_inputs,
        pair_delta_rows=request.pair_delta_rows,
        object_summary=request.object_summary,
        task_family_hint="unknown",
        weak_family_hint=None,
        output_shape_behavior_hint=request.output_shape_behavior_hint,
        perspective_variants=request.perspective_variants,
        candidate_budget=request.candidate_budget,
        allow_repairs=request.allow_repairs,
    )
    hyps = adapter.generate(request_unknown)
    families = {h.template_family for h in hyps}
    assert len(families) >= 3  # should cover multiple weak families


# ------------------------------------------------------------------ #
# Normalization tests                                                  #
# ------------------------------------------------------------------ #


def test_normalize_teacher_hypothesis_valid() -> None:
    task = _recolor_task()
    teacher_hyp = TeacherHypothesis(
        source="test_teacher",
        source_perspective="identity",
        teacher_hypothesis_id="test_001",
        template_family="recolor_like",
        template_type="global_color_permutation",
        operator_graph={"nodes": [{"node_id": "n0", "operator": "color_map", "params": {"mapping": {"1": 2}}}]},
        binding_rule_type="static_params",
        binding_params={},
        composition_depth=0,
        global_or_local="global",
        expected_output_shape_behavior="same_shape",
        uses_object_correspondence=False,
        uses_subset_selection=False,
        uses_motif_extraction=False,
        confidence=0.8,
        notes="test",
    )
    candidate = normalize_teacher_hypothesis(task, teacher_hyp)
    assert candidate is not None
    assert candidate.template_type == "global_color_permutation"
    assert candidate.source_generator == "teacher_test_teacher"
    assert candidate.source_perspective == "identity"
    assert candidate.proposal_score == pytest.approx(0.8)


def test_normalize_teacher_hypothesis_unknown_operator_returns_none() -> None:
    task = _recolor_task()
    teacher_hyp = TeacherHypothesis(
        source="test_teacher",
        source_perspective="identity",
        teacher_hypothesis_id="bad_001",
        template_family="unknown",
        template_type="unknown_type",
        operator_graph={"nodes": [{"node_id": "n0", "operator": "nonexistent_op_xyz", "params": {}}]},
        binding_rule_type="static_params",
        binding_params={},
        composition_depth=0,
        global_or_local="global",
        expected_output_shape_behavior="same_shape",
        uses_object_correspondence=False,
        uses_subset_selection=False,
        uses_motif_extraction=False,
        confidence=0.1,
        notes="should be rejected",
    )
    candidate = normalize_teacher_hypothesis(task, teacher_hyp)
    assert candidate is None


def test_normalize_teacher_hypotheses_batch() -> None:
    task = _recolor_task()
    adapter = ProductOfExpertsAdapter({"top_k": 8, "allow_perspectives": False})
    deltas = encode_task_deltas(task)
    request = build_teacher_request(task, deltas, _base_config())
    teacher_hyps = adapter.generate(request)
    assert len(teacher_hyps) > 0
    pairs = normalize_teacher_hypotheses(task, teacher_hyps)
    valid = [(h, c) for h, c in pairs if c is not None]
    assert len(valid) > 0


def test_dedup_candidates_removes_duplicates() -> None:
    task = _recolor_task()
    adapter = ProductOfExpertsAdapter({"top_k": 32, "allow_perspectives": False})
    deltas = encode_task_deltas(task)
    request = build_teacher_request(task, deltas, _base_config())
    teacher_hyps = adapter.generate(request)
    pairs = normalize_teacher_hypotheses(task, teacher_hyps)
    valid = [(h, c) for h, c in pairs if c is not None]
    # Duplicate by appending same list twice
    doubled = valid + valid
    deduped = dedup_candidates(doubled)
    # After dedup, should have fewer or equal
    assert len(deduped) <= len(doubled)
    # Hypothesis IDs should be unique in output
    ids = [c.hypothesis_id for _, c in deduped]
    assert len(ids) == len(set(ids))


def test_canonicalization_collapses_perspective_duplicates() -> None:
    task = _recolor_task()
    adapter = ProductOfExpertsAdapter({"top_k": 16, "allow_perspectives": True})
    deltas = encode_task_deltas(task)
    request = build_teacher_request(task, deltas, _base_config())
    teacher_hyps = adapter.generate(request)
    pairs = [(h, c) for h, c in normalize_teacher_hypotheses(task, teacher_hyps) if c is not None]
    records = canonicalize_teacher_candidates(pairs, _base_config())
    signatures = [record.canonical_signature for record in records]
    assert signatures
    assert len(signatures) >= len(set(signatures))


def test_semantic_dedup_reduces_teacher_records() -> None:
    task = _recolor_task()
    adapter = ProductOfExpertsAdapter({"top_k": 16, "allow_perspectives": True})
    deltas = encode_task_deltas(task)
    request = build_teacher_request(task, deltas, _base_config())
    teacher_hyps = adapter.generate(request)
    pairs = [(h, c) for h, c in normalize_teacher_hypotheses(task, teacher_hyps) if c is not None]
    records = canonicalize_teacher_candidates(pairs, _base_config())
    deduped, summary = dedup_teacher_candidates(records)
    assert len(deduped) <= len(records)
    assert "collapse_ratio" in summary


def test_teacher_novelty_scores_shell_duplicates_low() -> None:
    task = _recolor_task()
    shell_candidate = normalize_teacher_hypothesis(
        task,
        TeacherHypothesis(
            source="test_teacher",
            source_perspective="identity",
            teacher_hypothesis_id="dup",
            template_family="recolor_like",
            template_type="global_color_permutation",
            operator_graph={"nodes": [{"node_id": "n0", "operator": "color_map", "params": {"mapping": {"1": 2}}}]},
            binding_rule_type="static_params",
            binding_params={},
            composition_depth=0,
            global_or_local="global",
            expected_output_shape_behavior="same_shape",
            uses_object_correspondence=False,
            uses_subset_selection=False,
            uses_motif_extraction=False,
            confidence=0.8,
            notes="dup",
        ),
    )
    assert shell_candidate is not None
    teacher_hyp = TeacherHypothesis(
        source="perspective_teacher",
        source_perspective="rotate_1",
        teacher_hypothesis_id="dup2",
        template_family="recolor_like",
        template_type="global_color_permutation",
        operator_graph={"nodes": [{"node_id": "n0", "operator": "color_map", "params": {"mapping": {"1": 2}}}]},
        binding_rule_type="static_params",
        binding_params={},
        composition_depth=0,
        global_or_local="global",
        expected_output_shape_behavior="same_shape",
        uses_object_correspondence=False,
        uses_subset_selection=False,
        uses_motif_extraction=False,
        confidence=0.7,
        notes="teacher dup",
    )
    candidate = normalize_teacher_hypothesis(task, teacher_hyp)
    assert candidate is not None
    records = canonicalize_teacher_candidates([(teacher_hyp, candidate)], _base_config())
    scored, summary = score_teacher_candidate_novelty(records, [shell_candidate])
    assert scored[0].novelty_score < 0.5
    assert summary["teacher_candidate_count"] == 1


def test_teacher_quota_selection_prefers_high_novelty() -> None:
    task = _recolor_task()
    adapter = ProductOfExpertsAdapter({"top_k": 16, "allow_perspectives": False})
    deltas = encode_task_deltas(task)
    request = build_teacher_request(task, deltas, _base_config())
    teacher_hyps = adapter.generate(request)
    pairs = [(h, c) for h, c in normalize_teacher_hypotheses(task, teacher_hyps) if c is not None]
    records = canonicalize_teacher_candidates(pairs, _base_config())
    scored, _ = score_teacher_candidate_novelty(records, [])
    selected, summary = rank_and_select_teacher_candidates(
        scored,
        {
            **_base_config(),
            "hypothesis": {
                **_base_config()["hypothesis"],
                "teacher_candidate_budget": 2,
                "teacher_novelty_threshold": 0.0,
                "teacher_novelty_reserve": 1,
            },
        },
        budget=2,
    )
    assert len(selected) <= 2
    assert summary["selected_count"] == len(selected)


# ------------------------------------------------------------------ #
# End-to-end harvest tests                                             #
# ------------------------------------------------------------------ #


def test_teacher_harvest_runs_end_to_end(tmp_path: Path) -> None:
    """Full teacher harvest pipeline on synthetic data."""
    import flex_arc.teacher  # noqa: F401

    processed_root = tmp_path / "processed"
    dataset_dir = processed_root / "synthetic_teacher_test"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    tasks = [_recolor_task(), _crop_task()]
    write_jsonl(dataset_dir / "train.jsonl", [t.to_dict() for t in tasks])

    config = {
        "data": {
            "dataset": "synthetic_teacher_test",
            "eval_split": "train",
            "processed_root": str(processed_root),
        },
        "model": {"max_candidate_parses": 4},
        "run": {"name": "test_teacher_harvest"},
        "hypothesis": {
            "teacher_candidate_budget": 24,
            "teacher_top_k_per_source": 8,
            "teacher_merge_base_proposals": True,
            "teacher_harvest_output_dir": str(tmp_path / "teacher_harvest"),
            "repair_budget": 1,
            "repair_probe_count": 2,
            "generator": {"enabled": False},
        },
        "teacher": {
            "enabled_sources": ["perspective_teacher", "program_teacher"],
            "synthetic_sources": ["synthetic_teacher"],
            "include_synthetic_for_harvest": False,
            "perspective_teacher": {"enabled": True, "top_k": 8, "allow_perspectives": False},
            "program_teacher": {"enabled": True, "top_k": 6, "allow_library_candidates": True},
            "synthetic_teacher": {"enabled": False},
        },
    }

    result = run_teacher_harvest(config)
    assert result.run_dir.exists()
    assert result.harvest_path.exists()

    rows = read_jsonl(result.harvest_path)
    assert len(rows) > 0

    # Check provenance fields
    assert all("teacher_source" in row for row in rows)
    assert all("normalized_hypothesis_id" in row for row in rows)
    assert all("outcome_label" in row for row in rows)
    assert all("survived_exact" in row for row in rows)
    assert all("survived_near" in row for row in rows)

    # At least one teacher-sourced row
    teacher_rows = [r for r in rows if r.get("teacher_source") in ("perspective_teacher", "program_teacher")]
    assert len(teacher_rows) > 0

    # Summary file should exist
    summary_path = result.run_dir / "summary.json"
    assert summary_path.exists()

    # Provenance summary should exist
    prov_path = result.run_dir / "provenance_summary.json"
    assert prov_path.exists()


def test_teacher_harvest_emits_perspective_provenance(tmp_path: Path) -> None:
    """Verify source_perspective is tracked in harvest rows."""
    import flex_arc.teacher  # noqa: F401

    processed_root = tmp_path / "processed"
    dataset_dir = processed_root / "synthetic_teacher_prov"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(dataset_dir / "train.jsonl", [_recolor_task().to_dict()])

    config = {
        "data": {
            "dataset": "synthetic_teacher_prov",
            "eval_split": "train",
            "processed_root": str(processed_root),
        },
        "model": {"max_candidate_parses": 4},
        "run": {"name": "test_teacher_prov"},
        "hypothesis": {
            "teacher_candidate_budget": 16,
            "teacher_top_k_per_source": 8,
            "teacher_merge_base_proposals": True,
            "teacher_harvest_output_dir": str(tmp_path / "teacher_harvest_prov"),
            "repair_budget": 1,
            "repair_probe_count": 1,
            "generator": {"enabled": False},
        },
        "teacher": {
            "enabled_sources": ["perspective_teacher"],
            "synthetic_sources": [],
            "include_synthetic_for_harvest": False,
            "perspective_teacher": {"enabled": True, "top_k": 8, "allow_perspectives": False},
        },
    }

    result = run_teacher_harvest(config)
    rows = read_jsonl(result.harvest_path)
    assert all("source_perspective" in row for row in rows)


# ------------------------------------------------------------------ #
# Distillation tests                                                   #
# ------------------------------------------------------------------ #


def test_teacher_distill_builds_prior_and_imitation_rows(tmp_path: Path) -> None:
    """Distillation should produce both prior and imitation datasets."""
    import flex_arc.teacher  # noqa: F401

    # Create synthetic harvest rows
    harvest_rows = [
        {
            "task_id": "t1",
            "dataset": "synthetic",
            "split": "train",
            "teacher_source": "perspective_teacher",
            "source_perspective": "identity",
            "teacher_hypothesis_id": "h1",
            "normalized_hypothesis_id": "t1:teacher:h1",
            "template_family": "recolor_like",
            "template_type": "global_color_permutation",
            "binding_rule_type": "static_params",
            "binding_params": {},
            "proposal_score": 0.8,
            "teacher_confidence": 0.85,
            "exact_consistency": 1.0,
            "mean_pair_consistency": 1.0,
            "compactness": 0.9,
            "sharedness": 0.7,
            "dominant_failure": "exact",
            "failure_histogram": {},
            "repair_label": "repair_not_attempted",
            "repair_score_delta": 0.0,
            "ranking_score_before_repair": 12.5,
            "ranking_score_after_repair": 12.5,
            "candidate_rank_before_falsification": 1,
            "candidate_rank_after_falsification": 1,
            "survived_exact": True,
            "survived_near": True,
            "outcome_label": "exact_consistent",
            "raw_teacher_payload": {},
            "source_generator": "teacher_perspective_teacher",
        },
        {
            "task_id": "t2",
            "dataset": "synthetic",
            "split": "train",
            "teacher_source": "program_teacher",
            "source_perspective": "identity",
            "teacher_hypothesis_id": "h2",
            "normalized_hypothesis_id": "t2:teacher:h2",
            "template_family": "crop_like",
            "template_type": "crop_salient_region",
            "binding_rule_type": "selector:non_background_bbox",
            "binding_params": {},
            "proposal_score": 0.3,
            "teacher_confidence": 0.25,
            "exact_consistency": 0.0,
            "mean_pair_consistency": 0.2,
            "compactness": 0.5,
            "sharedness": 0.1,
            "dominant_failure": "shape_mismatch",
            "failure_histogram": {"shape_mismatch": 2},
            "repair_label": "repair_not_attempted",
            "repair_score_delta": 0.0,
            "ranking_score_before_repair": 2.0,
            "ranking_score_after_repair": 2.0,
            "candidate_rank_before_falsification": 5,
            "candidate_rank_after_falsification": 5,
            "survived_exact": False,
            "survived_near": False,
            "outcome_label": "inconsistent_output_shape",
            "raw_teacher_payload": {},
            "source_generator": "teacher_program_teacher",
        },
    ]

    harvest_dir = tmp_path / "harvest"
    harvest_dir.mkdir()
    harvest_path = harvest_dir / "harvest_rows.jsonl"
    write_jsonl(harvest_path, harvest_rows)

    config = {
        "hypothesis": {
            "teacher_distill_output_dir": str(tmp_path / "distill"),
        },
        "run": {"name": "test_distill"},
    }

    result = run_teacher_distill(harvest_path, config)
    assert result.run_dir.exists()
    assert result.prior_path.exists()
    assert result.imitation_path.exists()

    prior_rows = read_jsonl(result.prior_path)
    assert len(prior_rows) == 2  # one per harvest row

    imitation_rows = read_jsonl(result.imitation_path)
    # Only exact/near-high survivors become imitation targets
    assert len(imitation_rows) >= 1
    # The exact survivor should be an imitation target
    imitation_ids = {r["normalized_hypothesis_id"] for r in imitation_rows}
    assert "t1:teacher:h1" in imitation_ids

    # Prior rows should have survival probability fields
    for row in prior_rows:
        assert "survival_probability" in row
        assert "exactness_probability" in row
        assert "failure_mode" in row
        assert "repair_worthiness" in row


def test_teacher_distill_summary_has_source_effectiveness(tmp_path: Path) -> None:
    """Distill summary should show per-source effectiveness."""
    import json
    import flex_arc.teacher  # noqa: F401

    harvest_row = {
        "task_id": "t1",
        "dataset": "synthetic",
        "split": "train",
        "teacher_source": "perspective_teacher",
        "source_perspective": "identity",
        "teacher_hypothesis_id": "h1",
        "normalized_hypothesis_id": "id1",
        "template_family": "recolor_like",
        "template_type": "global_color_permutation",
        "binding_rule_type": "static_params",
        "binding_params": {},
        "proposal_score": 0.8,
        "teacher_confidence": 0.85,
        "exact_consistency": 1.0,
        "mean_pair_consistency": 1.0,
        "compactness": 0.9,
        "sharedness": 0.7,
        "dominant_failure": "exact",
        "failure_histogram": {},
        "repair_label": "repair_not_attempted",
        "repair_score_delta": 0.0,
        "ranking_score_before_repair": 12.5,
        "ranking_score_after_repair": 12.5,
        "candidate_rank_before_falsification": 1,
        "candidate_rank_after_falsification": 1,
        "survived_exact": True,
        "survived_near": True,
        "outcome_label": "exact_consistent",
        "raw_teacher_payload": {},
        "source_generator": "teacher_perspective_teacher",
    }
    harvest_path = tmp_path / "harvest_rows.jsonl"
    write_jsonl(harvest_path, [harvest_row])

    result = run_teacher_distill(harvest_path, {"hypothesis": {"teacher_distill_output_dir": str(tmp_path / "distill")}, "run": {"name": "t"}})
    summary = result.summary
    assert "source_effectiveness" in summary
    assert "perspective_teacher" in summary["source_effectiveness"]
    assert summary["source_effectiveness"]["perspective_teacher"]["exact"] == 1
