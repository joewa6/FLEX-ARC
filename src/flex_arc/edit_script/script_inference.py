from __future__ import annotations

import dataclasses
import pickle
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flex_arc.data.types import ArcTask
from flex_arc.edit_script.primitive_edits import canonical_edit_name
from flex_arc.edit_script.script_features import build_pair_script_feature_row
from flex_arc.hypothesis.types import HypothesisCandidate, PairDeltaRecord


@dataclass(frozen=True)
class TaskScriptHints:
    first_edit: str
    first_edit_confidence: float
    second_edit: str
    second_edit_confidence: float
    has_second_edit: bool
    has_second_edit_confidence: float
    one_step_sufficient: bool
    one_step_sufficient_confidence: float
    preferred_order: str
    preferred_order_confidence: float
    script_signature: str
    script_signature_confidence: float
    pair_rows: list[dict[str, Any]]


def load_script_model_bundle(path: str | Path) -> dict[str, Any]:
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def _average_probabilities(model, matrix) -> dict[str, float]:
    if not hasattr(model, "predict_proba"):
        label = str(model.predict(matrix)[0])
        return {label: 1.0}
    probs = model.predict_proba(matrix)
    classes = [str(item) for item in model.classes_]
    totals: dict[str, float] = defaultdict(float)
    for row in probs:
        for label, score in zip(classes, row):
            totals[label] += float(score)
    count = max(1, len(probs))
    return {label: score / count for label, score in totals.items()}


def infer_task_script_hints(task: ArcTask, model_path: str | Path) -> TaskScriptHints:
    bundle = load_script_model_bundle(model_path)
    vectorizer = bundle["vectorizer"]
    rows = [build_pair_script_feature_row(task, pair_index) for pair_index, _ in enumerate(task.train_pairs)]
    matrix = vectorizer.transform([{key: row[key] for key in bundle["feature_columns"]} for row in rows])
    first_probs = _average_probabilities(bundle["first_edit_model"], matrix)
    second_probs = _average_probabilities(bundle["second_edit_model"], matrix)
    has_second_probs = _average_probabilities(bundle["has_second_edit_model"], matrix)
    one_step_probs = _average_probabilities(bundle["one_step_sufficient_model"], matrix)
    order_probs = _average_probabilities(bundle["preferred_order_model"], matrix)
    script_probs = _average_probabilities(bundle["script_model"], matrix)
    first_edit, first_conf = max(first_probs.items(), key=lambda item: item[1])
    second_edit, second_conf = max(second_probs.items(), key=lambda item: item[1])
    has_second_label, has_second_conf = max(has_second_probs.items(), key=lambda item: item[1])
    one_step_label, one_step_conf = max(one_step_probs.items(), key=lambda item: item[1])
    preferred_order, preferred_order_conf = max(order_probs.items(), key=lambda item: item[1])
    script_signature, script_conf = max(script_probs.items(), key=lambda item: item[1])
    return TaskScriptHints(
        first_edit=first_edit,
        first_edit_confidence=float(first_conf),
        second_edit=second_edit,
        second_edit_confidence=float(second_conf),
        has_second_edit=has_second_label in {"1", "True", "true", "yes"} or has_second_label == "1",
        has_second_edit_confidence=float(has_second_conf),
        one_step_sufficient=one_step_label in {"1", "True", "true", "yes"} or one_step_label == "1",
        one_step_sufficient_confidence=float(one_step_conf),
        preferred_order=preferred_order,
        preferred_order_confidence=float(preferred_order_conf),
        script_signature=script_signature,
        script_signature_confidence=float(script_conf),
        pair_rows=rows,
    )


def _hypothesis_edit_sequence(hypothesis: HypothesisCandidate) -> list[str]:
    return [canonical_edit_name(node.operator) for node in hypothesis.operator_graph.nodes]


def score_hypothesis_with_script_hints(
    hypothesis: HypothesisCandidate,
    hints: TaskScriptHints,
    *,
    weight: float = 0.35,
) -> tuple[float, dict[str, Any]]:
    edits = _hypothesis_edit_sequence(hypothesis)
    if not edits:
        return 0.0, {"matched": []}
    bonus = 0.0
    matched: list[str] = []
    if edits[0] == hints.first_edit:
        bonus += weight * hints.first_edit_confidence
        matched.append("first_edit")
    else:
        bonus -= 0.8 * weight * hints.first_edit_confidence
        matched.append("first_edit_mismatch")
    if len(edits) > 1:
        bonus += 0.1 * weight * hints.has_second_edit_confidence
        if hints.one_step_sufficient:
            bonus -= 1.0 * weight * hints.one_step_sufficient_confidence
            matched.append("one_step_penalty")
        if hints.has_second_edit and edits[1] == hints.second_edit:
            bonus += 0.9 * weight * hints.second_edit_confidence
            matched.append("second_edit")
        elif hints.has_second_edit:
            bonus -= 0.6 * weight * hints.second_edit_confidence
            matched.append("second_edit_mismatch")
    elif not hints.has_second_edit:
        bonus += 0.35 * weight * hints.has_second_edit_confidence
        matched.append("single_step")
    else:
        bonus -= 0.9 * weight * hints.has_second_edit_confidence
        matched.append("missing_second_edit")
    if len(edits) == 1 and hints.one_step_sufficient:
        bonus += 0.8 * weight * hints.one_step_sufficient_confidence
        matched.append("one_step_sufficient")
    elif len(edits) == 1 and not hints.one_step_sufficient:
        bonus -= 0.5 * weight * hints.one_step_sufficient_confidence
        matched.append("one_step_mismatch")
    signature = "->".join(edits)
    if len(edits) > 1 and hints.preferred_order != "single":
        if signature == hints.preferred_order:
            bonus += 0.7 * weight * hints.preferred_order_confidence
            matched.append("preferred_order")
        elif sorted(edits[:2]) == sorted(hints.preferred_order.split("->")):
            bonus -= 0.7 * weight * hints.preferred_order_confidence
            matched.append("preferred_order_mismatch")
    if signature == hints.script_signature:
        bonus += 0.75 * weight * hints.script_signature_confidence
        matched.append("script_signature")
    elif hints.has_second_edit and len(edits) == 1 and edits[0] == hints.first_edit:
        bonus -= 0.5 * weight * hints.has_second_edit_confidence
    return float(bonus), {"matched": matched, "edits": edits}


def maybe_apply_script_hints_to_hypotheses(
    task: ArcTask,
    deltas: list[PairDeltaRecord],
    hypotheses: list[HypothesisCandidate],
    config: dict[str, Any],
) -> list[HypothesisCandidate]:
    hypothesis_cfg = config.get("hypothesis", {})
    if not bool(hypothesis_cfg.get("script_prior_enabled", False)):
        return hypotheses
    model_path = hypothesis_cfg.get("script_prior_model_path")
    if not model_path:
        return hypotheses
    hints = infer_task_script_hints(task, model_path)
    weight = float(hypothesis_cfg.get("script_prior_weight", 0.35))
    reranked: list[HypothesisCandidate] = []
    for hypothesis in hypotheses:
        bonus, detail = score_hypothesis_with_script_hints(hypothesis, hints, weight=weight)
        reranked.append(
            dataclasses.replace(
                hypothesis,
                proposal_score=float(hypothesis.proposal_score + bonus),
                metadata={
                    **(hypothesis.metadata or {}),
                    "script_prior_bonus": bonus,
                    "script_prior_detail": detail,
                    "script_prior_hint": {
                        "first_edit": hints.first_edit,
                        "second_edit": hints.second_edit,
                        "has_second_edit": hints.has_second_edit,
                        "one_step_sufficient": hints.one_step_sufficient,
                        "preferred_order": hints.preferred_order,
                        "script_signature": hints.script_signature,
                    },
                },
            )
        )
    return sorted(reranked, key=lambda item: item.proposal_score, reverse=True)
