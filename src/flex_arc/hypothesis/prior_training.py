from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import nn

from flex_arc.hypothesis.prior_features import NEAR_OUTCOME_LABELS, build_feature_spec, vectorize_feature_row
from flex_arc.hypothesis.prior_metrics import binary_calibration_rows, label_histogram, multiclass_accuracy
from flex_arc.hypothesis.prior_model import PriorModelBundle, build_model_from_bundle, HypothesisPriorModel
from flex_arc.utils.logging import make_run_dir
from flex_arc.utils.seed import set_seed
from flex_arc.utils.serialization import read_jsonl, write_json

REGRESSION_TARGETS = [
    "exact_consistency",
    "mean_pair_consistency",
    "sharedness",
    "ranking_score_after_repair",
    "near_to_exact_score",   # new: continuous proxy for near→exact promotability
]


def _split_rows(rows: list[dict[str, Any]], validation_fraction: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["task_id"]), []).append(row)
    task_ids = sorted(grouped)
    split_idx = max(1, int(len(task_ids) * (1.0 - validation_fraction)))
    train_ids = set(task_ids[:split_idx])
    train_rows = [row for row in rows if str(row["task_id"]) in train_ids]
    val_rows = [row for row in rows if str(row["task_id"]) not in train_ids]
    if not val_rows:
        val_rows = train_rows[-max(1, len(train_rows) // 5) :]
        train_rows = train_rows[: max(1, len(train_rows) - len(val_rows))]
    return train_rows, val_rows


def _tensorize(rows: list[dict[str, Any]], feature_spec: dict[str, Any]) -> dict[str, torch.Tensor]:
    outcome_index = {label: idx for idx, label in enumerate(feature_spec["outcome_labels"])}
    failure_index = {label: idx for idx, label in enumerate(feature_spec["failure_mode_labels"])}
    repair_index = {label: idx for idx, label in enumerate(feature_spec["repair_labels"])}
    features = torch.tensor([vectorize_feature_row(row, feature_spec) for row in rows], dtype=torch.float32)

    # survival: near OR exact (broad positive — model learns "worth pursuing")
    survival = torch.tensor(
        [1.0 if (row["outcome_label"] == "exact_consistent" or row["outcome_label"] in NEAR_OUTCOME_LABELS) else 0.0 for row in rows],
        dtype=torch.float32,
    )
    # exact_binary: exact-only (sharp positive — model learns "this is the target outcome")
    exact_binary = torch.tensor(
        [1.0 if row["outcome_label"] == "exact_consistent" else 0.0 for row in rows],
        dtype=torch.float32,
    )

    # Handle outcome_label values that may have been produced by old code (near_consistent)
    # and map them to a valid index gracefully.
    def _safe_outcome_index(label: str) -> int:
        if label in outcome_index:
            return outcome_index[label]
        # Legacy label "near_consistent" → map to near_generic
        if label == "near_consistent":
            return outcome_index.get("near_generic", 0)
        return 0

    def _safe_failure_index(label: str) -> int:
        if label in failure_index:
            return failure_index[label]
        if label == "near_consistent":
            return failure_index.get("near_generic", 0)
        return 0

    failure = torch.tensor([_safe_failure_index(row["failure_mode_label"]) for row in rows], dtype=torch.long)
    repair = torch.tensor([repair_index[row["repair_label"]] for row in rows], dtype=torch.long)
    regression = torch.tensor(
        [[float(row.get(key, 0.0)) for key in REGRESSION_TARGETS] for row in rows],
        dtype=torch.float32,
    )
    exact_labels = torch.tensor([_safe_outcome_index(row["outcome_label"]) for row in rows], dtype=torch.long)

    family_counts: dict[str, int] = {}
    outcome_counts: dict[str, int] = {}
    for row in rows:
        family = str(row.get("task_family_hint", "unknown"))
        outcome = str(row.get("outcome_label", "unknown"))
        family_counts[family] = family_counts.get(family, 0) + 1
        outcome_counts[outcome] = outcome_counts.get(outcome, 0) + 1

    sample_weights = []
    for row in rows:
        family = str(row.get("task_family_hint", "unknown"))
        outcome = str(row.get("outcome_label", "unknown"))
        family_weight = len(rows) / max(1, len(family_counts) * family_counts[family])
        outcome_weight = len(rows) / max(1, len(outcome_counts) * outcome_counts[outcome])
        # Boost exact rows heavily — they are only ~1.4% of data (32/2251)
        # Without a strong boost the model never learns the exact→near boundary.
        exact_bonus = (
            8.0 if outcome == "exact_consistent"
            else 2.5 if outcome in {"near_repairable", "near_color"}  # closest to exact
            else 1.5 if outcome in {"near_local", "near_high_consist"}
            else 1.25 if outcome == "inconsistent_output_shape"
            else 1.0
        )
        weak_bonus = 1.5 if family in {
            "crop_like", "recolor_like", "translate_like",
            "tile_like", "delete_or_isolate_like", "constant_fill_like",
        } else 1.0
        sample_weights.append(float(family_weight * outcome_weight * exact_bonus * weak_bonus))

    weights = torch.tensor(sample_weights, dtype=torch.float32)
    return {
        "features": features,
        "survival": survival,
        "exact_binary": exact_binary,
        "failure": failure,
        "repair": repair,
        "regression": regression,
        "outcome": exact_labels,
        "weights": weights,
    }


def train_hypothesis_prior(config: dict[str, Any]) -> Path:
    hypothesis_cfg = config.get("hypothesis", {})
    train_cfg = config.get("train", {})
    set_seed(int(config.get("seed", 0)))
    dataset_path = Path(hypothesis_cfg.get("dataset_path", "outputs/hypothesis_datasets/plan5_candidate_dataset.jsonl"))
    rows = read_jsonl(dataset_path)
    feature_spec = build_feature_spec(rows)
    train_rows, val_rows = _split_rows(rows, float(hypothesis_cfg.get("dataset_validation_fraction", 0.2)))
    train_tensors = _tensorize(train_rows, feature_spec)
    val_tensors = _tensorize(val_rows, feature_spec)
    input_dim = train_tensors["features"].shape[1]
    model = HypothesisPriorModel(
        input_dim=input_dim,
        hidden_dim=int(hypothesis_cfg.get("prior_hidden_dim", 128)),
        depth=int(hypothesis_cfg.get("prior_depth", 2)),
        dropout=float(hypothesis_cfg.get("prior_dropout", 0.1)),
        failure_classes=len(feature_spec["failure_mode_labels"]),
        repair_classes=len(feature_spec["repair_labels"]),
        regression_targets=len(REGRESSION_TARGETS),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=float(train_cfg.get("lr", 1e-3)))
    bce = nn.BCEWithLogitsLoss(reduction="none")
    ce = nn.CrossEntropyLoss(reduction="none")
    mse = nn.MSELoss(reduction="none")
    epochs = int(train_cfg.get("epochs", hypothesis_cfg.get("prior_epochs", 30)))
    for _ in range(epochs):
        model.train()
        outputs = model(train_tensors["features"])
        survival_loss = bce(outputs["survival_logits"], train_tensors["survival"])
        # exact_binary loss: forces the model to sharply distinguish exact from near
        exact_loss = bce(outputs["exact_logits"], train_tensors["exact_binary"])
        failure_loss = ce(outputs["failure_logits"], train_tensors["failure"])
        repair_loss = ce(outputs["repair_logits"], train_tensors["repair"])
        regression_loss = mse(outputs["regression"], train_tensors["regression"]).mean(dim=1)
        weights = train_tensors["weights"]
        loss = (
            (survival_loss * weights).mean()
            + 2.0 * (exact_loss * weights).mean()   # 2x weight: exact prediction is the key signal
            + (failure_loss * weights).mean()
            + 0.5 * (repair_loss * weights).mean()
            + 0.25 * (regression_loss * weights).mean()
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        train_out = model(train_tensors["features"])
        val_out = model(val_tensors["features"])
    train_survival_prob = torch.sigmoid(train_out["survival_logits"]).tolist()
    val_survival_prob = torch.sigmoid(val_out["survival_logits"]).tolist()
    train_exact_prob = torch.sigmoid(train_out["exact_logits"]).tolist()
    val_exact_prob = torch.sigmoid(val_out["exact_logits"]).tolist()
    train_failure_pred = train_out["failure_logits"].argmax(dim=1).tolist()
    val_failure_pred = val_out["failure_logits"].argmax(dim=1).tolist()
    train_repair_pred = train_out["repair_logits"].argmax(dim=1).tolist()
    val_repair_pred = val_out["repair_logits"].argmax(dim=1).tolist()
    out_root = Path(hypothesis_cfg.get("model_output_dir", "outputs/hypothesis_models"))
    run_dir = make_run_dir(out_root, hypothesis_cfg.get("model_name", "plan5b_prior"))
    bundle = PriorModelBundle(
        feature_spec=feature_spec,
        hidden_dim=int(hypothesis_cfg.get("prior_hidden_dim", 128)),
        depth=int(hypothesis_cfg.get("prior_depth", 2)),
        dropout=float(hypothesis_cfg.get("prior_dropout", 0.1)),
        regression_targets=list(REGRESSION_TARGETS),
        state_dict=model.state_dict(),
    )
    model_path = run_dir / "model.pt"
    torch.save(bundle.to_dict(), model_path)
    write_json(run_dir / "feature_spec.json", feature_spec)
    metrics = {
        "train_rows": len(train_rows),
        "validation_rows": len(val_rows),
        "input_dim": input_dim,
        "failure_accuracy_train": multiclass_accuracy(train_failure_pred, train_tensors["failure"].tolist()),
        "failure_accuracy_validation": multiclass_accuracy(val_failure_pred, val_tensors["failure"].tolist()),
        "repair_accuracy_train": multiclass_accuracy(train_repair_pred, train_tensors["repair"].tolist()),
        "repair_accuracy_validation": multiclass_accuracy(val_repair_pred, val_tensors["repair"].tolist()),
        "survival_brier_train": sum((p - y) ** 2 for p, y in zip(train_survival_prob, train_tensors["survival"].tolist())) / max(1, len(train_rows)),
        "survival_brier_validation": sum((p - y) ** 2 for p, y in zip(val_survival_prob, val_tensors["survival"].tolist())) / max(1, len(val_rows)),
        # Key diagnostic: how well does the model distinguish exact from near?
        "exact_brier_train": sum((p - y) ** 2 for p, y in zip(train_exact_prob, train_tensors["exact_binary"].tolist())) / max(1, len(train_rows)),
        "exact_brier_validation": sum((p - y) ** 2 for p, y in zip(val_exact_prob, val_tensors["exact_binary"].tolist())) / max(1, len(val_rows)),
        "mean_exact_prob_on_exact_train": float(sum(p for p, y in zip(train_exact_prob, train_tensors["exact_binary"].tolist()) if y == 1.0) / max(1, sum(1 for y in train_tensors["exact_binary"].tolist() if y == 1.0))),
        "mean_exact_prob_on_near_train": float(sum(p for p, y in zip(train_exact_prob, train_tensors["exact_binary"].tolist()) if y == 0.0) / max(1, sum(1 for y in train_tensors["exact_binary"].tolist() if y == 0.0))),
        "train_outcome_histogram": label_histogram([row["outcome_label"] for row in train_rows]),
        "validation_outcome_histogram": label_histogram([row["outcome_label"] for row in val_rows]),
        "mean_sample_weight_train": float(train_tensors["weights"].mean().item()),
        "max_sample_weight_train": float(train_tensors["weights"].max().item()),
    }
    write_json(run_dir / "metrics.json", metrics)
    write_json(
        run_dir / "calibration.json",
        {
            "train": binary_calibration_rows(train_survival_prob, [int(item) for item in train_tensors["survival"].tolist()]),
            "validation": binary_calibration_rows(val_survival_prob, [int(item) for item in val_tensors["survival"].tolist()]),
        },
    )
    write_json(run_dir / "model_bundle_summary.json", asdict(bundle) | {"state_dict": "<omitted>"})
    return run_dir
