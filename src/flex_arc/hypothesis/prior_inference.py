from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from flex_arc.data.types import ArcTask
from flex_arc.hypothesis.binding_rule_inferer import infer_bindings_for_hypothesis
from flex_arc.hypothesis.pair_delta_encoder import PairDeltaRecord
from flex_arc.hypothesis.prior_features import make_hypothesis_feature_row, vectorize_feature_row
from flex_arc.hypothesis.types import HypothesisCandidate


@lru_cache(maxsize=4)
def _load_bundle(model_path: str) -> tuple[Any, dict[str, Any], list[str]]:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on local env
        raise RuntimeError("Learned prior scoring requires PyTorch to be installed.") from exc
    from flex_arc.hypothesis.prior_model import PriorModelBundle, build_model_from_bundle

    raw = torch.load(model_path, map_location="cpu", weights_only=True)
    bundle = PriorModelBundle(
        feature_spec=raw["feature_spec"],
        hidden_dim=int(raw["hidden_dim"]),
        depth=int(raw["depth"]),
        dropout=float(raw["dropout"]),
        regression_targets=list(raw["regression_targets"]),
        state_dict=raw["state_dict"],
    )
    model = build_model_from_bundle(bundle)
    return model, bundle.feature_spec, bundle.regression_targets


def score_hypotheses_with_prior(
    task: ArcTask,
    deltas: list[PairDeltaRecord],
    hypotheses: list[HypothesisCandidate],
    model_path: str | Path,
) -> list[dict[str, Any]]:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on local env
        raise RuntimeError("Learned prior scoring requires PyTorch to be installed.") from exc

    model, feature_spec, regression_targets = _load_bundle(str(model_path))
    rows = []
    features = []
    for hypothesis in hypotheses:
        bindings = infer_bindings_for_hypothesis(task, hypothesis)
        feature_row = make_hypothesis_feature_row(task, deltas, hypothesis, bindings)
        rows.append((hypothesis, feature_row))
        features.append(vectorize_feature_row(feature_row, feature_spec))
    if not features:
        return []
    tensor = torch.tensor(features, dtype=torch.float32)
    with torch.no_grad():
        outputs = model(tensor)
        survival = torch.sigmoid(outputs["survival_logits"]).tolist()
        # exact_logits may not exist in older model bundles — graceful fallback
        if "exact_logits" in outputs:
            exact = torch.sigmoid(outputs["exact_logits"]).tolist()
        else:
            exact = [float(s) * 0.5 for s in survival]  # rough proxy for old models
        failure = torch.softmax(outputs["failure_logits"], dim=1).tolist()
        repair = torch.softmax(outputs["repair_logits"], dim=1).tolist()
        regression = outputs["regression"].tolist()
    failure_labels = feature_spec["failure_mode_labels"]
    repair_labels = feature_spec["repair_labels"]
    out_rows: list[dict[str, Any]] = []
    for idx, (hypothesis, feature_row) in enumerate(rows):
        failure_probs = {label: float(prob) for label, prob in zip(failure_labels, failure[idx])}
        repair_probs = {label: float(prob) for label, prob in zip(repair_labels, repair[idx])}
        regression_map = {key: float(value) for key, value in zip(regression_targets, regression[idx])}
        exact_prob = float(exact[idx])
        # prior_score: heavily weight exact prediction — this is the key signal
        # near_to_exact_score from regression further refines the rank within near rows
        prior_score = float(
            0.5 * float(survival[idx])
            + 2.0 * exact_prob                                              # exact prediction dominates
            + 0.5 * repair_probs.get("repair_helped", 0.0)
            + 0.3 * regression_map.get("near_to_exact_score", 0.0)
            + 0.2 * regression_map.get("mean_pair_consistency", 0.0)
            + 0.1 * regression_map.get("sharedness", 0.0)
            - 0.5 * failure_probs.get("junk", 0.0)
        )
        out_rows.append(
            {
                "hypothesis_id": hypothesis.hypothesis_id,
                "trace_id": hypothesis.trace_id,
                "template_type": hypothesis.template_type,
                "feature_row": feature_row,
                "survival_probability": float(survival[idx]),
                "exact_probability": exact_prob,
                "failure_probabilities": failure_probs,
                "repair_probabilities": repair_probs,
                "regression_predictions": regression_map,
                "prior_score": prior_score,
            }
        )
    return out_rows
