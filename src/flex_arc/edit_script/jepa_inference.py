"""
JEPA inference: score candidate edit scripts against pair deltas.

Primary entry-point for the shell integration:
    score_candidates(task, deltas, candidates, model_path) -> list[float]

Returns a compatibility score in [0, 1] for each candidate.
Higher = more compatible with the observed pairwise transformation pattern.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from flex_arc.edit_script.jepa_features import (
    candidate_to_script_row,
    encode_delta_features,
    encode_script_features,
)
from flex_arc.edit_script.jepa_model import JEPACompatibilityModel
from flex_arc.edit_script.script_features import build_pair_script_feature_row


# ------------------------------------------------------------------ #
# Model cache (avoid repeated disk loads during one eval run)
# ------------------------------------------------------------------ #
_model_cache: dict[str, tuple[JEPACompatibilityModel, dict[str, Any]]] = {}


def _load_model(model_path: str | Path) -> tuple[JEPACompatibilityModel, dict[str, Any]]:
    key = str(model_path)
    if key not in _model_cache:
        model, spec = JEPACompatibilityModel.load(Path(model_path))
        model.eval()
        _model_cache[key] = (model, spec)
    return _model_cache[key]


# ------------------------------------------------------------------ #
# Per-pair delta aggregation
# ------------------------------------------------------------------ #

def _aggregate_delta_vecs(delta_vecs: list[list[float]]) -> list[float]:
    """Mean-pool delta feature vectors across training pairs."""
    if not delta_vecs:
        return [0.0] * len(delta_vecs[0]) if delta_vecs else []
    n = len(delta_vecs[0])
    agg = [0.0] * n
    for vec in delta_vecs:
        for i, v in enumerate(vec):
            agg[i] += v / len(delta_vecs)
    return agg


# ------------------------------------------------------------------ #
# Public API
# ------------------------------------------------------------------ #

def score_candidates(
    task: Any,
    candidates: list[Any],
    model_path: str | Path,
) -> list[float]:
    """
    Score each candidate against the mean pairwise delta of the task.

    Parameters
    ----------
    task       : ArcTask
    candidates : list of HypothesisCandidate (or dicts with same fields)
    model_path : path to jepa_model.pt

    Returns
    -------
    list of float in [0, 1], one score per candidate.
    Empty list if model cannot be loaded.
    """
    if not candidates:
        return []

    try:
        model, _ = _load_model(model_path)
    except Exception:
        return [0.5] * len(candidates)  # neutral fallback

    # Build aggregate delta vector over training pairs
    delta_vecs: list[list[float]] = []
    for pair_index, pair in enumerate(task.train_pairs):
        if pair.output is None:
            continue
        try:
            row = build_pair_script_feature_row(task, pair_index)
            delta_vecs.append(encode_delta_features(row))
        except Exception:
            continue

    if not delta_vecs:
        return [0.5] * len(candidates)

    agg_delta = _aggregate_delta_vecs(delta_vecs)

    # Encode candidates
    script_vecs: list[list[float]] = []
    for cand in candidates:
        try:
            script_row = candidate_to_script_row(cand)
            script_vecs.append(encode_script_features(script_row))
        except Exception:
            script_vecs.append([0.0] * len(script_vecs[0]) if script_vecs else [])

    if not all(script_vecs):
        return [0.5] * len(candidates)

    # Build tensors (broadcast delta across all candidates)
    with torch.no_grad():
        n = len(candidates)
        delta_tensor  = torch.tensor([agg_delta] * n, dtype=torch.float32)
        script_tensor = torch.tensor(script_vecs,    dtype=torch.float32)
        out = model(delta_tensor, script_tensor)
        scores = torch.sigmoid(out["compat_logits"]).tolist()

    return [float(s) for s in scores]


def score_single(
    delta_vec: list[float],
    script_row: dict[str, Any],
    model_path: str | Path,
) -> dict[str, float]:
    """
    Score a single (delta_vec, script_row) pair and return all head scores.

    Returns
    -------
    dict with keys: compatibility, second_step, repair_helpful, order_probs
    """
    try:
        model, _ = _load_model(model_path)
    except Exception:
        return {"compatibility": 0.5, "second_step": 0.5, "repair_helpful": 0.5}

    script_vec = encode_script_features(script_row)

    with torch.no_grad():
        d = torch.tensor([delta_vec],  dtype=torch.float32)
        s = torch.tensor([script_vec], dtype=torch.float32)
        out = model(d, s)
        compat    = float(torch.sigmoid(out["compat_logits"])[0].item())
        ss        = float(torch.sigmoid(out["second_step_logits"])[0].item())
        repair    = float(torch.sigmoid(out["repair_logits"])[0].item())
        order_p   = torch.softmax(out["order_logits"][0], dim=-1).tolist()

    return {
        "compatibility":  compat,
        "second_step":    ss,
        "repair_helpful": repair,
        "order_probs":    order_p,
    }


def get_embeddings(
    delta_vecs: list[list[float]],
    script_vecs: list[list[float]],
    model_path: str | Path,
) -> dict[str, list[list[float]]]:
    """
    Return z_delta and z_script latent vectors for a batch.
    Useful for t-SNE/UMAP visualisation.
    """
    model, _ = _load_model(model_path)
    with torch.no_grad():
        d = torch.tensor(delta_vecs,  dtype=torch.float32)
        s = torch.tensor(script_vecs, dtype=torch.float32)
        z_delta, z_script = model.encode(d, s)
    return {
        "z_delta":  z_delta.tolist(),
        "z_script": z_script.tolist(),
    }
