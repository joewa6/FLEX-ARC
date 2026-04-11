"""
JEPA visualisation.

Generates the five plots specified in PLAN7-JEPA-SIDEQUEST.md:

  1. Compatibility score histogram (exact / near / wrong-order / junk)
  2. t-SNE of latent space (z_delta + z_script), colored by family / outcome
  3. One-step vs two-step composition confusion matrix
  4. Repair helpfulness calibration
  5. Shell-level ablation bars (compatibility vs baseline ordering)

Plots are written to ``<run_dir>/plots/``.

Dependencies: matplotlib (always available), scikit-learn for t-SNE.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


# ------------------------------------------------------------------ #
# Lazy imports with graceful fallback
# ------------------------------------------------------------------ #

def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _tsne_embed(vectors: np.ndarray, seed: int = 0) -> np.ndarray:
    from sklearn.manifold import TSNE
    n = len(vectors)
    perplexity = min(30, max(5, n // 5))
    tsne = TSNE(n_components=2, random_state=seed, perplexity=perplexity, n_iter=1000)
    return tsne.fit_transform(vectors.astype(np.float32))


# ------------------------------------------------------------------ #
# Plot 1 — Compatibility score histogram
# ------------------------------------------------------------------ #

def plot_compat_histogram(
    rows: list[dict[str, Any]],
    compat_scores: list[float],
    run_dir: Path,
) -> Path:
    plt = _mpl()
    categories = {
        "positive":       [],
        "hard_neg_order": [],
        "random_neg":     [],
        "family_neg":     [],
    }
    for row, score in zip(rows, compat_scores):
        neg_type = row.get("neg_type", "random_neg")
        if neg_type not in categories:
            neg_type = "random_neg"
        categories[neg_type].append(score)

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = {
        "positive":       "#2ecc71",
        "hard_neg_order": "#e74c3c",
        "random_neg":     "#95a5a6",
        "family_neg":     "#e67e22",
    }
    bins = np.linspace(0, 1, 26)
    for label, scores in categories.items():
        if scores:
            ax.hist(scores, bins=bins, alpha=0.6, label=label, color=colors.get(label, "blue"), density=True)

    ax.set_xlabel("Compatibility score")
    ax.set_ylabel("Density")
    ax.set_title("JEPA Compatibility Score Distribution")
    ax.legend()
    ax.grid(alpha=0.3)

    out = run_dir / "plots" / "compat_histogram.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


# ------------------------------------------------------------------ #
# Plot 2 — t-SNE latent space
# ------------------------------------------------------------------ #

def plot_latent_tsne(
    embeddings_npz: Path,
    rows: list[dict[str, Any]],
    run_dir: Path,
    color_by: str = "task_family",
) -> Path:
    plt = _mpl()
    data  = np.load(embeddings_npz)
    z_d   = data["z_delta"]
    z_s   = data["z_script"]
    # Use mean of z_delta and z_script for joint embedding
    z     = np.concatenate([z_d, z_s], axis=-1)

    if len(z) < 10:
        out = run_dir / "plots" / f"tsne_{color_by}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "Too few points for t-SNE", ha="center", va="center")
        fig.savefig(out, dpi=100)
        plt.close(fig)
        return out

    coords = _tsne_embed(z)

    # Color by category
    if color_by == "compatible":
        labels = data["compatible"].astype(int)
        label_names = {0: "incompatible", 1: "compatible"}
        palette = ["#e74c3c", "#2ecc71"]
    elif color_by == "second_step":
        labels = data["second_step"].astype(int)
        label_names = {0: "one-step", 1: "two-step"}
        palette = ["#3498db", "#e67e22"]
    else:
        # task_family from rows
        families = [r.get("task_family", "") for r in rows]
        unique_fams = sorted(set(families))
        fam_to_idx  = {f: i for i, f in enumerate(unique_fams)}
        labels     = np.array([fam_to_idx.get(f, 0) for f in families])
        label_names = fam_to_idx
        import matplotlib.cm as cm
        cmap = cm.get_cmap("tab20", len(unique_fams))
        palette = [cmap(i) for i in range(len(unique_fams))]

    fig, ax = plt.subplots(figsize=(8, 6))
    for val, name in label_names.items():
        mask = labels == val
        if not mask.any():
            continue
        color = palette[val] if val < len(palette) else "gray"
        ax.scatter(coords[mask, 0], coords[mask, 1], s=8, alpha=0.5,
                   label=str(name), c=[color] * int(mask.sum()))

    ax.set_title(f"JEPA Latent t-SNE  (colored by {color_by})")
    ax.legend(markerscale=2, bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
    ax.set_xticks([]); ax.set_yticks([])

    out = run_dir / "plots" / f"tsne_{color_by}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


# ------------------------------------------------------------------ #
# Plot 3 — One-step vs two-step confusion matrix
# ------------------------------------------------------------------ #

def plot_composition_confusion(
    rows: list[dict[str, Any]],
    model_path: Path,
    run_dir: Path,
) -> Path:
    plt  = _mpl()
    from flex_arc.edit_script.jepa_model import JEPACompatibilityModel
    import torch

    model, _ = JEPACompatibilityModel.load(model_path)
    model.eval()

    delta_vecs  = torch.tensor([r["delta_vec"]  for r in rows], dtype=torch.float32)
    script_vecs = torch.tensor([r["script_vec"] for r in rows], dtype=torch.float32)
    labels      = [int(r.get("has_second_step", 0)) for r in rows]

    with torch.no_grad():
        out  = model(delta_vecs, script_vecs)
        preds = (torch.sigmoid(out["second_step_logits"]) > 0.5).long().tolist()

    # Confusion matrix
    cm_data = np.zeros((2, 2), dtype=int)
    for pred, label in zip(preds, labels):
        cm_data[label][pred] += 1

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm_data, cmap="Blues", aspect="auto")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["pred:one-step", "pred:two-step"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["true:one-step", "true:two-step"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm_data[i, j]), ha="center", va="center",
                    color="white" if cm_data[i, j] > cm_data.max() * 0.5 else "black")
    ax.set_title("One-step vs Two-step Confusion")
    fig.colorbar(im, ax=ax)

    out = run_dir / "plots" / "composition_confusion.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


# ------------------------------------------------------------------ #
# Plot 4 — Repair helpfulness calibration
# ------------------------------------------------------------------ #

def plot_repair_calibration(
    rows: list[dict[str, Any]],
    model_path: Path,
    run_dir: Path,
) -> Path:
    plt  = _mpl()
    from flex_arc.edit_script.jepa_model import JEPACompatibilityModel
    import torch

    model, _ = JEPACompatibilityModel.load(model_path)
    model.eval()

    delta_vecs  = torch.tensor([r["delta_vec"]  for r in rows], dtype=torch.float32)
    script_vecs = torch.tensor([r["script_vec"] for r in rows], dtype=torch.float32)
    actual      = [int(r.get("repair_helpful", 0)) for r in rows]

    with torch.no_grad():
        out  = model(delta_vecs, script_vecs)
        pred_scores = torch.sigmoid(out["repair_logits"]).tolist()

    # Calibration: bin scores, compute actual rate
    n_bins = 10
    bins   = np.linspace(0, 1, n_bins + 1)
    bin_means = []
    actual_rates = []
    for i in range(n_bins):
        mask = [j for j, s in enumerate(pred_scores) if bins[i] <= s < bins[i + 1]]
        if not mask:
            continue
        bin_means.append(float(np.mean([pred_scores[j] for j in mask])))
        actual_rates.append(float(np.mean([actual[j] for j in mask])))

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="perfect calibration")
    if bin_means:
        ax.scatter(bin_means, actual_rates, s=60, color="#e74c3c", zorder=3)
        ax.plot(bin_means, actual_rates, color="#e74c3c", label="model")
    ax.set_xlabel("Predicted repair helpfulness")
    ax.set_ylabel("Actual repair success rate")
    ax.set_title("Repair Helpfulness Calibration")
    ax.legend()
    ax.grid(alpha=0.3)

    out = run_dir / "plots" / "repair_calibration.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


# ------------------------------------------------------------------ #
# Plot 5 — Shell-level ablation bars
# ------------------------------------------------------------------ #

def plot_ablation_bars(
    ablation_results: list[dict[str, Any]],
    run_dir: Path,
) -> Path:
    """
    ablation_results: list of {
        'label': str,
        'script_exact_match': float,
        'exact_hypothesis_recall': float,
        'avg_search_steps': float,
        'junk_rate': float,
    }
    """
    plt = _mpl()
    if not ablation_results:
        out = run_dir / "plots" / "ablation_bars.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No ablation data", ha="center", va="center")
        fig.savefig(out, dpi=100)
        plt.close(fig)
        return out

    labels  = [r["label"] for r in ablation_results]
    metrics = ["script_exact_match", "exact_hypothesis_recall", "avg_search_steps", "junk_rate"]
    n_metrics = len(metrics)
    n_configs = len(labels)

    fig, axes = plt.subplots(1, n_metrics, figsize=(4 * n_metrics, 4))
    for ax, metric in zip(axes, metrics):
        values = [r.get(metric, 0.0) for r in ablation_results]
        colors = ["#3498db"] * n_configs
        colors[0] = "#95a5a6"  # baseline is grey
        bars = ax.bar(range(n_configs), values, color=colors)
        ax.set_xticks(range(n_configs))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
        ax.set_title(metric.replace("_", "\n"), fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7)

    fig.suptitle("JEPA Shell-level Ablation", fontsize=11)
    out = run_dir / "plots" / "ablation_bars.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


# ------------------------------------------------------------------ #
# Entrypoint: generate all plots for a completed run
# ------------------------------------------------------------------ #

def generate_all_plots(run_dir: Path) -> list[Path]:
    """
    Generate all five diagnostic plots from a training run directory.

    Expects:
      run_dir/jepa_model.pt
      run_dir/embeddings.npz
      run_dir/jepa_pairs.jsonl  OR  a paired dataset_path in resolved_config
    """
    from flex_arc.utils.config import load_config
    from flex_arc.utils.serialization import read_jsonl

    run_dir = Path(run_dir)
    model_path = run_dir / "jepa_model.pt"
    embeddings_path = run_dir / "embeddings.npz"

    # Find dataset
    cfg_path = run_dir / "resolved_config.yaml"
    if cfg_path.exists():
        cfg = load_config(cfg_path)
        dataset_path_str = cfg.get("jepa", {}).get("dataset_path", "")
        dataset_path = Path(dataset_path_str) if dataset_path_str else None
    else:
        dataset_path = None

    if dataset_path is None or not dataset_path.exists():
        # Try the parent of the model run dir
        dataset_path = run_dir.parent / "jepa_pairs.jsonl"

    if not dataset_path or not dataset_path.exists():
        print(f"Cannot find jepa_pairs.jsonl for plotting in {run_dir}")
        return []

    rows = read_jsonl(dataset_path)
    val_rows = [r for r in rows if r.get("jepa_split") == "validation"]
    if not val_rows:
        val_rows = rows[:min(500, len(rows))]  # fallback

    # Compute scores for histogram
    from flex_arc.edit_script.jepa_model import JEPACompatibilityModel
    import torch
    model, _ = JEPACompatibilityModel.load(model_path)
    model.eval()
    d = torch.tensor([r["delta_vec"]  for r in val_rows], dtype=torch.float32)
    s = torch.tensor([r["script_vec"] for r in val_rows], dtype=torch.float32)
    with torch.no_grad():
        out = model(d, s)
        scores = torch.sigmoid(out["compat_logits"]).tolist()

    plots: list[Path] = []
    try:
        plots.append(plot_compat_histogram(val_rows, scores, run_dir))
        print(f"  ✓ compat_histogram")
    except Exception as exc:
        print(f"  ✗ compat_histogram: {exc}")

    if embeddings_path.exists():
        for color_by in ("compatible", "second_step", "task_family"):
            try:
                plots.append(plot_latent_tsne(embeddings_path, rows, run_dir, color_by=color_by))
                print(f"  ✓ tsne_{color_by}")
            except Exception as exc:
                print(f"  ✗ tsne_{color_by}: {exc}")

    try:
        plots.append(plot_composition_confusion(val_rows, model_path, run_dir))
        print(f"  ✓ composition_confusion")
    except Exception as exc:
        print(f"  ✗ composition_confusion: {exc}")

    try:
        plots.append(plot_repair_calibration(val_rows, model_path, run_dir))
        print(f"  ✓ repair_calibration")
    except Exception as exc:
        print(f"  ✗ repair_calibration: {exc}")

    return plots
