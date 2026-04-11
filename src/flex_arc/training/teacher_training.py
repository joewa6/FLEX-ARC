"""
Teacher prior training.

Trains the prior model on teacher-harvested rows (harvest_rows.jsonl).
The harvest rows carry the full prior-training feature schema so they
feed directly into train_hypothesis_prior without any translation.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def train_teacher_prior(config: dict[str, Any]) -> Path:
    """
    Train the hypothesis prior on teacher-harvested rows.

    Reads harvest_rows.jsonl from the configured teacher_harvest_path.
    """
    hypothesis_cfg = config.get("hypothesis", {})

    harvest_path = hypothesis_cfg.get(
        "teacher_harvest_path",
        "outputs/teacher_harvest/plan6_teacher_harvest/harvest_rows.jsonl",
    )

    patched_config = dict(config)
    patched_hypothesis = dict(hypothesis_cfg)
    patched_hypothesis["dataset_path"] = harvest_path
    patched_hypothesis["model_name"] = hypothesis_cfg.get(
        "teacher_prior_model_name", "plan6_teacher_prior"
    )
    patched_config["hypothesis"] = patched_hypothesis

    from flex_arc.hypothesis.prior_training import train_hypothesis_prior

    return train_hypothesis_prior(patched_config)
