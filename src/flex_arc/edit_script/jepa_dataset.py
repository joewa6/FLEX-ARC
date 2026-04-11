"""
JEPA compatibility dataset builder.

Each row is a (pair_delta, script) pair with labels:
  - compatible        : 1 if the script correctly explains the delta
  - has_second_step   : ground truth from script length
  - preferred_order   : ground truth order string (e.g., "crop->recolor")
  - repair_helpful    : 1 if a repair on this (delta, script) would help (from harvest)

Negatives:
  - random_neg   : script from a different task (random family swap)
  - hard_neg     : wrong-order variant (crop->recolor becomes recolor->crop)
  - family_neg   : script from a wrong but confusable family

Sources:
  1. Script dataset pairs.jsonl (positive pairs with gold scripts)
  2. Optional: harvest_rows.jsonl (near-exact rows give repair_helpful labels)
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from flex_arc.edit_script.jepa_features import encode_delta_features, encode_script_features
from flex_arc.utils.config import save_yaml
from flex_arc.utils.logging import make_run_dir
from flex_arc.utils.serialization import read_jsonl, write_json, write_jsonl


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def _stable_split(task_id: str, val_fraction: float) -> str:
    bucket = sum(ord(c) for c in task_id) % 100
    return "validation" if bucket < int(val_fraction * 100) else "train"


def _script_row_from_pair_row(row: dict[str, Any]) -> dict[str, Any]:
    """Extract the script descriptor from a full pair row."""
    return {
        "template_type": row.get("template_type", "other"),
        "binding_rule_type": row.get("binding_rule_type", "other"),
        "composition_depth": row.get("composition_depth", row.get("script_length", 1) - 1),
        "proposal_score": row.get("proposal_score", 0.5),
        "expected_output_shape_behavior": (
            "same" if row.get("same_shape", 1) else "shrink"
        ),
        "is_global": 1,
        "uses_correspondence": int(row.get("matched_correspondence_count", 0) > 0),
        "has_second_edit": row.get("has_second_edit", 0),
        "has_second_step": row.get("has_second_edit", 0),
        "script_length": row.get("script_length", 1),
        "first_edit": row.get("first_edit", "unknown"),
        "second_edit": row.get("second_edit", "none"),
        "script_signature": row.get("script_signature", ""),
        "preferred_order": row.get("preferred_order", "single"),
    }


def _flip_order(row: dict[str, Any]) -> dict[str, Any] | None:
    """Return a wrong-order variant of a two-step script row, or None."""
    first = row.get("first_edit", "unknown")
    second = row.get("second_edit", "none")
    if second in ("none", "unknown") or first == second:
        return None
    flipped = {**row}
    flipped["first_edit"] = second
    flipped["second_edit"] = first
    flipped["script_signature"] = f"{second}->{first}"
    flipped["preferred_order"] = f"{second}->{first}"
    flipped["neg_type"] = "hard_neg_order"
    return flipped


def _build_neg_pool(
    rows: list[dict[str, Any]],
    rng: random.Random,
    neg_per_pos: int,
) -> list[dict[str, Any]]:
    """
    Build a pool of (pair_delta, script, labels=0) negatives.

    Strategy:
    1. For each row, sample ``neg_per_pos`` scripts from different tasks.
    2. For each two-step row, add a wrong-order hard negative.
    3. For each row, optionally add a cross-family negative.
    """
    # Group rows by task_id for fast exclusion
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_task[row["task_id"]].append(row)
    all_task_ids = list(by_task.keys())

    negatives: list[dict[str, Any]] = []

    for row in rows:
        delta_vec = encode_delta_features(row)
        split = row.get("jepa_split", "train")

        # 1. Random negatives from different tasks
        other_tasks = [t for t in all_task_ids if t != row["task_id"]]
        if not other_tasks:
            continue
        sampled_tasks = rng.sample(other_tasks, min(neg_per_pos, len(other_tasks)))
        for other_task_id in sampled_tasks:
            other_row = rng.choice(by_task[other_task_id])
            script_desc = _script_row_from_pair_row(other_row)
            script_vec = encode_script_features(script_desc)
            negatives.append({
                "anchor_task_id": row["task_id"],
                "anchor_pair_index": row.get("pair_index", 0),
                "script_task_id": other_task_id,
                "delta_vec": delta_vec,
                "script_vec": script_vec,
                "script_desc": script_desc,
                "compatible": 0,
                "has_second_step": int(script_desc.get("has_second_edit", 0)),
                "preferred_order": script_desc.get("preferred_order", "single"),
                "repair_helpful": 0,
                "neg_type": "random_neg",
                "jepa_split": split,
            })

        # 2. Hard negative: wrong order
        script_desc = _script_row_from_pair_row(row)
        flipped = _flip_order(script_desc)
        if flipped is not None:
            script_vec = encode_script_features(flipped)
            negatives.append({
                "anchor_task_id": row["task_id"],
                "anchor_pair_index": row.get("pair_index", 0),
                "script_task_id": row["task_id"],
                "delta_vec": delta_vec,
                "script_vec": script_vec,
                "script_desc": flipped,
                "compatible": 0,
                "has_second_step": int(flipped.get("has_second_edit", 0)),
                "preferred_order": flipped.get("preferred_order", "single"),
                "repair_helpful": 0,
                "neg_type": "hard_neg_order",
                "jepa_split": split,
            })

    return negatives


# ------------------------------------------------------------------ #
# Harvest integration: repair_helpful labels
# ------------------------------------------------------------------ #

def _load_harvest_labels(harvest_path: Path) -> dict[str, int]:
    """
    Returns a dict: task_id -> repair_helpful (0/1).
    repair_helpful = 1 if the best repair improved mean_pair_consistency.
    """
    labels: dict[str, int] = {}
    if not harvest_path.exists():
        return labels
    for row in read_jsonl(harvest_path):
        task_id = row.get("task_id", "")
        if not task_id:
            continue
        repair_delta = float(row.get("repair_score_delta", 0.0))
        labels[task_id] = max(labels.get(task_id, 0), int(repair_delta > 0.0))
    return labels


# ------------------------------------------------------------------ #
# Public API
# ------------------------------------------------------------------ #

def build_jepa_dataset(config: dict[str, Any]) -> Path:
    """
    Build a JEPA compatibility dataset from an existing script pairs.jsonl.

    Config keys (under ``jepa``):
      script_dataset_path  : path to script dataset pairs.jsonl (required)
      harvest_path         : optional harvest_rows.jsonl for repair_helpful labels
      neg_per_pos          : number of random negatives per positive (default 3)
      validation_fraction  : fraction for validation split (default 0.2)
      dataset_output_dir   : output directory (default outputs/jepa_datasets)
      name                 : run name prefix (default jepa_dataset)
      seed                 : random seed (default 0)
    """
    jepa_cfg = config.setdefault("jepa", {})
    script_dataset_path = Path(jepa_cfg["script_dataset_path"])
    harvest_path_str = jepa_cfg.get("harvest_path", "")
    harvest_path = Path(harvest_path_str) if harvest_path_str else None
    neg_per_pos = int(jepa_cfg.get("neg_per_pos", 3))
    val_fraction = float(jepa_cfg.get("validation_fraction", 0.2))
    seed = int(config.get("seed", 0))
    rng = random.Random(seed)

    # Load script rows
    rows = read_jsonl(script_dataset_path)
    if not rows:
        raise ValueError(f"No rows in {script_dataset_path}")

    # Load repair labels from harvest if available
    repair_labels: dict[str, int] = {}
    if harvest_path is not None:
        repair_labels = _load_harvest_labels(harvest_path)

    # Build positives
    positives: list[dict[str, Any]] = []
    for row in rows:
        delta_vec = encode_delta_features(row)
        script_desc = _script_row_from_pair_row(row)
        script_vec = encode_script_features(script_desc)
        split = _stable_split(row["task_id"], val_fraction)
        positives.append({
            "anchor_task_id": row["task_id"],
            "anchor_pair_index": row.get("pair_index", 0),
            "script_task_id": row["task_id"],
            "delta_vec": delta_vec,
            "script_vec": script_vec,
            "script_desc": script_desc,
            "compatible": 1,
            "has_second_step": int(script_desc.get("has_second_edit", 0)),
            "preferred_order": script_desc.get("preferred_order", "single"),
            "repair_helpful": repair_labels.get(row["task_id"], 0),
            "neg_type": "positive",
            "jepa_split": split,
            # Extra metadata for diagnostics
            "task_family": row.get("task_family", ""),
            "script_signature": row.get("script_signature", ""),
            "script_exact": row.get("script_exact", True),
            "origin": row.get("origin", ""),
        })

    # Assign jepa_split to all rows before building negatives
    for row in rows:
        row["jepa_split"] = _stable_split(row["task_id"], val_fraction)

    # Build negatives
    negatives = _build_neg_pool(rows, rng, neg_per_pos)

    all_pairs = positives + negatives
    rng.shuffle(all_pairs)

    # Summary
    n_pos = sum(1 for r in all_pairs if r["compatible"] == 1)
    n_neg = sum(1 for r in all_pairs if r["compatible"] == 0)
    n_train = sum(1 for r in all_pairs if r["jepa_split"] == "train")
    n_val = sum(1 for r in all_pairs if r["jepa_split"] == "validation")
    neg_types: dict[str, int] = defaultdict(int)
    for r in all_pairs:
        neg_types[r["neg_type"]] += 1

    summary = {
        "total_pairs": len(all_pairs),
        "positives": n_pos,
        "negatives": n_neg,
        "train": n_train,
        "validation": n_val,
        "neg_type_counts": dict(neg_types),
        "repair_helpful_positives": sum(r["repair_helpful"] for r in all_pairs if r["compatible"] == 1),
        "source_script_dataset": str(script_dataset_path),
        "source_harvest": str(harvest_path) if harvest_path else None,
    }

    run_dir = make_run_dir(
        jepa_cfg.get("dataset_output_dir", "outputs/jepa_datasets"),
        jepa_cfg.get("name", "jepa_dataset"),
    )
    write_jsonl(run_dir / "jepa_pairs.jsonl", all_pairs)
    write_json(run_dir / "jepa_summary.json", summary)
    save_yaml(run_dir / "resolved_config.yaml", config)
    return run_dir
