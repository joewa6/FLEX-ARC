"""
JEPA evaluation metrics.

Computes:
  - compatibility accuracy / AUROC
  - second_step accuracy
  - preferred_order accuracy
  - repair_helpful accuracy
  - neg-type breakdown (random vs hard vs family)
  - per-family compatibility accuracy
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from flex_arc.edit_script.jepa_features import encode_delta_features, encode_script_features
from flex_arc.edit_script.jepa_model import JEPACompatibilityModel, order_class_index
from flex_arc.utils.serialization import read_jsonl, write_json


# ------------------------------------------------------------------ #
# AUROC (small implementation, avoids scikit-learn dependency)
# ------------------------------------------------------------------ #

def _auroc(scores: list[float], labels: list[int]) -> float:
    """
    Wilcoxon-Mann-Whitney AUROC.
    Sort by ascending score, sum ranks of positives.
    AUROC = (R_sum - n_pos*(n_pos+1)/2) / (n_pos * n_neg)
    """
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    # Sort ascending so highest-scored positives get highest ranks
    paired = sorted(zip(scores, labels))
    rank_sum = 0.0
    for rank, (_, label) in enumerate(paired, 1):
        if label == 1:
            rank_sum += rank
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def _accuracy(preds: list[Any], labels: list[Any]) -> float:
    if not preds:
        return 0.0
    return sum(int(p == l) for p, l in zip(preds, labels)) / len(preds)


# ------------------------------------------------------------------ #
# Evaluation
# ------------------------------------------------------------------ #

def eval_jepa_model(config: dict[str, Any]) -> dict[str, Any]:
    """
    Evaluate a trained JEPA model on a jepa_pairs.jsonl dataset.

    Config keys (under ``jepa``):
      dataset_path  : path to jepa_pairs.jsonl   (required)
      model_path    : path to jepa_model.pt       (required)
      split         : which split to eval on      (default "validation")
    """
    jepa_cfg = config.get("jepa", {})
    dataset_path = Path(jepa_cfg["dataset_path"])
    model_path   = Path(jepa_cfg["model_path"])
    split        = jepa_cfg.get("split", "validation")

    rows = [r for r in read_jsonl(dataset_path) if r.get("jepa_split") == split]
    if not rows:
        return {"error": f"No rows with split={split} in {dataset_path}"}

    model, _ = JEPACompatibilityModel.load(model_path)
    model.eval()

    delta_vecs  = torch.tensor([r["delta_vec"]  for r in rows], dtype=torch.float32)
    script_vecs = torch.tensor([r["script_vec"] for r in rows], dtype=torch.float32)
    compatible  = [int(r["compatible"]) for r in rows]
    has_second  = [int(r.get("has_second_step", 0)) for r in rows]
    order_idx   = [order_class_index(str(r.get("preferred_order", "single"))) for r in rows]
    repair      = [int(r.get("repair_helpful", 0)) for r in rows]
    neg_types   = [r.get("neg_type", "unknown") for r in rows]
    families    = [r.get("task_family", "") for r in rows]

    with torch.no_grad():
        out = model(delta_vecs, script_vecs)
        compat_scores   = torch.sigmoid(out["compat_logits"]).tolist()
        compat_preds    = [int(s > 0.5) for s in compat_scores]
        ss_preds        = [int(torch.sigmoid(x).item() > 0.5) for x in out["second_step_logits"]]
        order_preds     = out["order_logits"].argmax(dim=-1).tolist()
        repair_preds    = [int(torch.sigmoid(x).item() > 0.5) for x in out["repair_logits"]]

    # Core metrics
    auroc     = _auroc(compat_scores, compatible)
    compat_acc = _accuracy(compat_preds, compatible)
    ss_acc     = _accuracy(ss_preds, has_second)
    order_acc  = _accuracy(order_preds, order_idx)
    repair_acc = _accuracy(repair_preds, repair)

    # Positive / negative breakdown
    pos_scores = [s for s, l in zip(compat_scores, compatible) if l == 1]
    neg_scores = [s for s, l in zip(compat_scores, compatible) if l == 0]
    mean_pos_score = sum(pos_scores) / max(1, len(pos_scores))
    mean_neg_score = sum(neg_scores) / max(1, len(neg_scores))

    # Per neg-type accuracy
    neg_type_acc: dict[str, float] = {}
    for nt in set(neg_types):
        idx_nt = [i for i, t in enumerate(neg_types) if t == nt]
        preds_nt = [compat_preds[i] for i in idx_nt]
        labels_nt = [compatible[i] for i in idx_nt]
        neg_type_acc[nt] = _accuracy(preds_nt, labels_nt)

    # Per-family compatibility accuracy (positives only)
    family_acc: dict[str, float] = {}
    for fam in set(families):
        idx_fam = [i for i, f in enumerate(families) if f == fam and compatible[i] == 1]
        if not idx_fam:
            continue
        preds_fam = [compat_preds[i] for i in idx_fam]
        labels_fam = [compatible[i] for i in idx_fam]
        family_acc[fam] = _accuracy(preds_fam, labels_fam)

    return {
        "split": split,
        "n_rows": len(rows),
        "n_pos": sum(compatible),
        "n_neg": len(compatible) - sum(compatible),
        "compatibility_accuracy": compat_acc,
        "compatibility_auroc": auroc,
        "mean_pos_compatibility_score": mean_pos_score,
        "mean_neg_compatibility_score": mean_neg_score,
        "score_separation": mean_pos_score - mean_neg_score,
        "second_step_accuracy": ss_acc,
        "order_accuracy": order_acc,
        "repair_accuracy": repair_acc,
        "per_neg_type_accuracy": neg_type_acc,
        "per_family_accuracy": family_acc,
    }


def run_eval(config: dict[str, Any]) -> Path:
    """
    Run evaluation and write metrics to the model directory.
    """
    jepa_cfg    = config.get("jepa", {})
    model_path  = Path(jepa_cfg["model_path"])
    model_dir   = model_path.parent

    metrics = eval_jepa_model(config)
    out_path = model_dir / "eval_metrics.json"
    write_json(out_path, metrics)

    # Pretty-print summary
    print(f"\n{'='*60}")
    print(f"JEPA Eval  split={metrics.get('split')}  n={metrics.get('n_rows')}")
    print(f"  compat_acc   = {metrics.get('compatibility_accuracy', 0):.3f}")
    print(f"  AUROC        = {metrics.get('compatibility_auroc', 0):.3f}")
    print(f"  separation   = {metrics.get('score_separation', 0):.3f}  "
          f"(pos={metrics.get('mean_pos_compatibility_score',0):.3f}  "
          f"neg={metrics.get('mean_neg_compatibility_score',0):.3f})")
    print(f"  second_step  = {metrics.get('second_step_accuracy', 0):.3f}")
    print(f"  order        = {metrics.get('order_accuracy', 0):.3f}")
    print(f"  repair       = {metrics.get('repair_accuracy', 0):.3f}")
    print(f"\n  Per neg-type accuracy:")
    for nt, acc in sorted((metrics.get("per_neg_type_accuracy") or {}).items()):
        print(f"    {nt:30s}  {acc:.3f}")
    print(f"\n  Per family (positives):")
    for fam, acc in sorted((metrics.get("per_family_accuracy") or {}).items()):
        print(f"    {fam:30s}  {acc:.3f}")
    print(f"{'='*60}")

    return out_path
