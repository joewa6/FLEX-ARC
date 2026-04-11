#!/usr/bin/env python3
"""
Full JEPA evaluation pipeline.

Phases:
  S1  Build script dataset (ARC + synthetic)
  S2  Build JEPA (pair_delta, script) compatibility pairs
  S3  Train JEPA dual-encoder model
  S4  Evaluate all metrics
  S5  Generate diagnostic plots
  S6  Write jepa_analysis.ipynb with best/worst tasks

Usage:
    python scripts/run_jepa_full_eval.py
    python scripts/run_jepa_full_eval.py --config configs/script/jepa_full_eval.yaml

    # Reuse an existing script dataset:
    python scripts/run_jepa_full_eval.py \
        --script-dataset outputs/script_datasets/<run>/pairs.jsonl

    # Reuse an existing JEPA pairs dataset:
    python scripts/run_jepa_full_eval.py \
        --jepa-dataset outputs/jepa_datasets/<run>/jepa_pairs.jsonl

    # Reuse a trained model (skip training, just eval + notebook):
    python scripts/run_jepa_full_eval.py \
        --jepa-dataset outputs/jepa_datasets/<run>/jepa_pairs.jsonl \
        --model-dir outputs/jepa_models/<run>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

# ------------------------------------------------------------------ #
# Paths
# ------------------------------------------------------------------ #

ROOT = Path(__file__).parent.parent


def _ts(label: str, t0: float) -> None:
    elapsed = time.time() - t0
    mins, secs = divmod(int(elapsed), 60)
    print(f"\n{'='*60}")
    print(f"  {label}  [{mins}m {secs:02d}s elapsed]")
    print(f"{'='*60}")


# ------------------------------------------------------------------ #
# Main pipeline
# ------------------------------------------------------------------ #

def run(
    config_path: Path,
    script_dataset: Path | None,
    jepa_dataset: Path | None,
    model_dir: Path | None,
) -> None:
    import sys
    sys.path.insert(0, str(ROOT / "src"))

    from flex_arc.edit_script.jepa_dataset import build_jepa_dataset
    from flex_arc.edit_script.jepa_metrics import eval_jepa_model, run_eval
    from flex_arc.edit_script.jepa_model import JEPACompatibilityModel
    from flex_arc.edit_script.jepa_training import train_jepa_model
    from flex_arc.edit_script.jepa_visualize import generate_all_plots
    from flex_arc.edit_script.script_dataset import build_script_dataset
    from flex_arc.utils.config import apply_overrides, load_config, save_yaml
    from flex_arc.utils.serialization import read_jsonl, write_json

    t0 = time.time()
    cfg = apply_overrides(load_config(config_path), [])
    jepa_cfg = cfg.setdefault("jepa", {})

    # ---------------------------------------------------------------- #
    # S1 — Script dataset
    # ---------------------------------------------------------------- #
    if script_dataset is not None and script_dataset.exists():
        script_pairs_path = script_dataset
        print(f"[S1] Reusing script dataset: {script_pairs_path}")
    else:
        _ts("S1 — Build script dataset (ARC + synthetic)", t0)
        script_run = build_script_dataset(cfg)
        script_pairs_path = script_run / "pairs.jsonl"
        print(f"  Script pairs: {script_pairs_path}")
        script_rows = read_jsonl(script_pairs_path)
        print(f"  Rows: {len(script_rows)}")

    cfg.setdefault("script", {})["dataset_path"] = str(script_pairs_path)
    jepa_cfg["script_dataset_path"] = str(script_pairs_path)

    # ---------------------------------------------------------------- #
    # S2 — JEPA pairs
    # ---------------------------------------------------------------- #
    if jepa_dataset is not None and jepa_dataset.exists():
        jepa_pairs_path = jepa_dataset
        print(f"[S2] Reusing JEPA dataset: {jepa_pairs_path}")
    else:
        _ts("S2 — Build JEPA compatibility pairs", t0)
        jepa_run = build_jepa_dataset(cfg)
        jepa_pairs_path = jepa_run / "jepa_pairs.jsonl"
        summary = json.loads((jepa_run / "jepa_summary.json").read_text())
        print(f"  Total pairs: {summary['total_pairs']}")
        print(f"  Positives:   {summary['positives']}")
        print(f"  Negatives:   {summary['negatives']}")
        print(f"    random: {summary['neg_type_counts'].get('random_neg', 0)}")
        print(f"    hard:   {summary['neg_type_counts'].get('hard_neg_order', 0)}")

    jepa_cfg["dataset_path"] = str(jepa_pairs_path)

    # ---------------------------------------------------------------- #
    # S3 — Train
    # ---------------------------------------------------------------- #
    if model_dir is not None and (model_dir / "jepa_model.pt").exists():
        print(f"[S3] Reusing trained model: {model_dir}")
    else:
        _ts("S3 — Train JEPA model", t0)
        model_dir = train_jepa_model(cfg)

    model_path = model_dir / "jepa_model.pt"
    jepa_cfg["model_path"] = str(model_path)

    # ---------------------------------------------------------------- #
    # S4 — Eval
    # ---------------------------------------------------------------- #
    _ts("S4 — Evaluate metrics", t0)
    cfg_eval = dict(cfg)
    cfg_eval["jepa"] = {**jepa_cfg, "split": "validation"}
    metrics = eval_jepa_model(cfg_eval)
    run_eval(cfg_eval)

    # ---------------------------------------------------------------- #
    # S5 — Plots
    # ---------------------------------------------------------------- #
    _ts("S5 — Generate diagnostic plots", t0)
    save_yaml(model_dir / "resolved_config.yaml", cfg)
    plots = generate_all_plots(model_dir)
    print(f"  {len(plots)} plots → {model_dir / 'plots'}/")

    # ---------------------------------------------------------------- #
    # S6 — Notebook
    # ---------------------------------------------------------------- #
    _ts("S6 — Write analysis notebook", t0)
    nb_path = _write_notebook(
        jepa_pairs_path=jepa_pairs_path,
        model_path=model_path,
        model_dir=model_dir,
        metrics=metrics,
        cfg=cfg,
    )
    print(f"  Notebook: {nb_path}")

    _ts("DONE", t0)
    print(f"\n  Model dir : {model_dir}")
    print(f"  Notebook  : {nb_path}")
    print(f"\n  Summary:")
    print(f"    AUROC                = {metrics.get('compatibility_auroc', 0):.3f}")
    print(f"    Compat acc           = {metrics.get('compatibility_accuracy', 0):.3f}")
    print(f"    Score separation     = {metrics.get('score_separation', 0):.3f}")
    print(f"    Order accuracy       = {metrics.get('order_accuracy', 0):.3f}")
    print(f"    Hard-neg order acc   = {metrics.get('per_neg_type_accuracy', {}).get('hard_neg_order', 0):.3f}")


# ------------------------------------------------------------------ #
# Notebook generator
# ------------------------------------------------------------------ #

def _write_notebook(
    jepa_pairs_path: Path,
    model_path: Path,
    model_dir: Path,
    metrics: dict,
    cfg: dict,
) -> Path:
    import nbformat

    nb = nbformat.v4.new_notebook()
    cells = []

    def md(src: str) -> None:
        cells.append(nbformat.v4.new_markdown_cell(src))

    def code(src: str) -> None:
        cells.append(nbformat.v4.new_code_cell(src))

    # ---------------------------------------------------------------- #
    # Header
    # ---------------------------------------------------------------- #
    md("""# JEPA Latent Compatibility — Full Evaluation

This notebook analyses the trained JEPA dual-encoder compatibility scorer.

**Architecture**: DeltaEncoder + ScriptEncoder → 4 heads (compatibility, second_step, order, repair)

**What it measures**:
- Does this candidate script induce the same latent transformation pattern as the training examples?
- One-step vs two-step gating
- Preferred composition order (crop→recolor vs recolor→crop)
- Repair helpfulness prediction
""")

    # ---------------------------------------------------------------- #
    # Setup
    # ---------------------------------------------------------------- #
    code(f"""\
import sys, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '../src')

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from collections import Counter, defaultdict

from flex_arc.edit_script.jepa_model import JEPACompatibilityModel, ORDER_CLASSES
from flex_arc.utils.serialization import read_jsonl

# ── paths ──────────────────────────────────────────────────
JEPA_DS    = Path({str(jepa_pairs_path)!r})
MODEL_PATH = Path({str(model_path)!r})
MODEL_DIR  = Path({str(model_dir)!r})
PLOTS_DIR  = MODEL_DIR / 'plots'

model, spec = JEPACompatibilityModel.load(MODEL_PATH)
model.eval()
print(f'Model spec: {{spec}}')
print(f'Parameters: {{sum(p.numel() for p in model.parameters()):,}}')
""")

    # ---------------------------------------------------------------- #
    # Load data
    # ---------------------------------------------------------------- #
    code("""\
all_rows = read_jsonl(JEPA_DS)
val_rows = [r for r in all_rows if r.get('jepa_split') == 'validation']
pos_val  = [r for r in val_rows if r['compatible'] == 1]
neg_val  = [r for r in val_rows if r['compatible'] == 0]
print(f'Val rows: {len(val_rows)}  (pos={len(pos_val)}, neg={len(neg_val)})')

# Score everything
delta_t  = torch.tensor([r['delta_vec']  for r in val_rows], dtype=torch.float32)
script_t = torch.tensor([r['script_vec'] for r in val_rows], dtype=torch.float32)
with torch.no_grad():
    out = model(delta_t, script_t)
    scores     = torch.sigmoid(out['compat_logits']).tolist()
    ss_scores  = torch.sigmoid(out['second_step_logits']).tolist()
    rep_scores = torch.sigmoid(out['repair_logits']).tolist()
    order_pred = out['order_logits'].argmax(dim=-1).tolist()

for i, row in enumerate(val_rows):
    row['_compat_score']    = scores[i]
    row['_ss_score']        = ss_scores[i]
    row['_repair_score']    = rep_scores[i]
    row['_order_pred']      = ORDER_CLASSES[order_pred[i]]

print('Scores attached to rows.')
""")

    # ---------------------------------------------------------------- #
    # Summary metrics
    # ---------------------------------------------------------------- #
    md("## Summary Metrics")
    code(f"""\
metrics = {json.dumps(metrics, indent=4)}

print(f"AUROC                  : {{metrics['compatibility_auroc']:.3f}}")
print(f"Compat accuracy        : {{metrics['compatibility_accuracy']:.3f}}")
print(f"Score separation       : {{metrics['score_separation']:.3f}}")
print(f"  pos mean             : {{metrics['mean_pos_compatibility_score']:.3f}}")
print(f"  neg mean             : {{metrics['mean_neg_compatibility_score']:.3f}}")
print(f"Second-step accuracy   : {{metrics['second_step_accuracy']:.3f}}")
print(f"Order accuracy         : {{metrics['order_accuracy']:.3f}}")
print(f"Repair accuracy        : {{metrics['repair_accuracy']:.3f}}")
print()
print("Per neg-type accuracy:")
for k, v in sorted(metrics.get('per_neg_type_accuracy', {{}}).items()):
    print(f"  {{k:35s}} {{v:.3f}}")
print()
print("Per family accuracy (positives):")
for k, v in sorted(metrics.get('per_family_accuracy', {{}}).items()):
    print(f"  {{k:35s}} {{v:.3f}}")
""")

    # ---------------------------------------------------------------- #
    # Plots
    # ---------------------------------------------------------------- #
    md("## Diagnostic Plots")
    code("""\
from IPython.display import Image, display
import os

for plot_name in ['compat_histogram', 'tsne_compatible', 'tsne_task_family',
                  'tsne_second_step', 'composition_confusion', 'repair_calibration']:
    p = PLOTS_DIR / f'{plot_name}.png'
    if p.exists():
        print(f'── {plot_name} ──')
        display(Image(str(p), width=700))
    else:
        print(f'[missing] {p}')
""")

    # ---------------------------------------------------------------- #
    # Per-family breakdown
    # ---------------------------------------------------------------- #
    md("## Per-Family Score Breakdown")
    code("""\
families = sorted(set(r.get('task_family', '') for r in pos_val))
print(f'{"Family":35s}  {"n":>4s}  {"mean_pos_score":>14s}  {"acc":>5s}')
print('-' * 65)
for fam in families:
    fam_rows = [r for r in pos_val if r.get('task_family', '') == fam]
    if not fam_rows:
        continue
    mean_s = np.mean([r['_compat_score'] for r in fam_rows])
    correct = sum(1 for r in fam_rows if r['_compat_score'] > 0.5)
    print(f'{fam:35s}  {len(fam_rows):4d}  {mean_s:14.3f}  {correct/len(fam_rows):5.3f}')
""")

    # ---------------------------------------------------------------- #
    # Order discrimination
    # ---------------------------------------------------------------- #
    md("## Order Discrimination (two-step positives)")
    code("""\
two_step = [r for r in pos_val if r.get('has_second_step', 0) == 1]
print(f'Two-step positive val rows: {len(two_step)}')
print()

true_orders  = [r.get('script_desc', {}).get('preferred_order', 'single') for r in two_step]
pred_orders  = [r['_order_pred'] for r in two_step]
correct_ord  = sum(t == p for t, p in zip(true_orders, pred_orders))
print(f'Order accuracy: {correct_ord}/{len(two_step)} = {correct_ord/max(1,len(two_step)):.3f}')

print()
print('Confusion (true → pred):')
conf = Counter(zip(true_orders, pred_orders))
for (t, p), n in sorted(conf.items(), key=lambda x: -x[1]):
    mark = '✓' if t == p else '✗'
    print(f'  {mark} {t:25s} → {p:25s}  n={n}')
""")

    # ---------------------------------------------------------------- #
    # Best tasks — positives with highest compatibility score
    # ---------------------------------------------------------------- #
    md("## Best Tasks — Positives Where JEPA Is Most Confident")
    code("""\
pos_sorted = sorted(pos_val, key=lambda r: r['_compat_score'], reverse=True)

print(f'{"Rank":>4s}  {"Task":22s}  {"Family":28s}  {"Score":>6s}  {"Sig":25s}  {"2nd?":>4s}')
print('-' * 100)
for i, row in enumerate(pos_sorted[:20], 1):
    sig   = row.get('script_desc', {}).get('script_signature', '?')
    ss    = row.get('has_second_step', 0)
    fam   = row.get('task_family', '?')[:28]
    tid   = row.get('anchor_task_id', '?')[:22]
    score = row['_compat_score']
    print(f'{i:4d}  {tid:22s}  {fam:28s}  {score:6.3f}  {sig:25s}  {ss:4d}')
""")

    # ---------------------------------------------------------------- #
    # Worst tasks — positives with lowest compatibility score (false negatives)
    # ---------------------------------------------------------------- #
    md("## Worst Tasks — Positives Where JEPA Is Least Confident (False Negatives)")
    code("""\
worst_pos = sorted(pos_val, key=lambda r: r['_compat_score'])

print(f'{"Rank":>4s}  {"Task":22s}  {"Family":28s}  {"Score":>6s}  {"Sig":25s}  {"Dom failure":20s}')
print('-' * 115)
for i, row in enumerate(worst_pos[:20], 1):
    sig   = row.get('script_desc', {}).get('script_signature', '?')
    fam   = row.get('task_family', '?')[:28]
    tid   = row.get('anchor_task_id', '?')[:22]
    score = row['_compat_score']
    # check if we wrongly predict it as incompatible
    wrong = '✗ WRONG' if score < 0.5 else '✓ ok'
    print(f'{i:4d}  {tid:22s}  {fam:28s}  {score:6.3f}  {sig:25s}  {wrong}')
""")

    # ---------------------------------------------------------------- #
    # False positives — negatives with high compatibility score
    # ---------------------------------------------------------------- #
    md("## False Positives — Negatives Scored as Compatible")
    code("""\
false_pos = sorted([r for r in neg_val if r['_compat_score'] > 0.5],
                   key=lambda r: r['_compat_score'], reverse=True)

print(f'False positives: {len(false_pos)} / {len(neg_val)} negatives')
print()
print(f'{"Rank":>4s}  {"Anchor task":22s}  {"Script task":22s}  {"Score":>6s}  {"Neg type":20s}  {"Sig":20s}')
print('-' * 100)
for i, row in enumerate(false_pos[:20], 1):
    anc  = row.get('anchor_task_id', '?')[:22]
    scr  = row.get('script_task_id', '?')[:22]
    nt   = row.get('neg_type', '?')[:20]
    sig  = row.get('script_desc', {}).get('script_signature', '?')[:20]
    score = row['_compat_score']
    print(f'{i:4d}  {anc:22s}  {scr:22s}  {score:6.3f}  {nt:20s}  {sig:20s}')
""")

    # ---------------------------------------------------------------- #
    # Hard negatives: order-flip breakdown
    # ---------------------------------------------------------------- #
    md("## Hard Negative Order-Flip Analysis")
    code("""\
hard_negs = [r for r in neg_val if r.get('neg_type') == 'hard_neg_order']
print(f'Hard order-flip negatives in val: {len(hard_negs)}')

if hard_negs:
    mean_score = np.mean([r['_compat_score'] for r in hard_negs])
    acc = np.mean([r['_compat_score'] < 0.5 for r in hard_negs])
    print(f'  Mean score (should be low): {mean_score:.3f}')
    print(f'  Correctly rejected:         {acc:.3f}')
    print()

    # Show the cases where the model was fooled
    fooled = [r for r in hard_negs if r['_compat_score'] >= 0.5]
    print(f'  Fooled cases: {len(fooled)}')
    for row in fooled[:10]:
        sig = row.get('script_desc', {}).get('script_signature', '?')
        tid = row.get('anchor_task_id', '?')[:20]
        print(f'    task={tid:20s}  flipped_sig={sig}  score={row["_compat_score"]:.3f}')
""")

    # ---------------------------------------------------------------- #
    # Score distribution plots inline
    # ---------------------------------------------------------------- #
    md("## Score Distribution by Outcome")
    code("""\
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Compat scores
ax = axes[0]
pos_scores = [r['_compat_score'] for r in pos_val]
neg_scores = [r['_compat_score'] for r in neg_val]
hard_neg_scores = [r['_compat_score'] for r in neg_val if r.get('neg_type') == 'hard_neg_order']
bins = np.linspace(0, 1, 30)
ax.hist(pos_scores,        bins=bins, alpha=0.6, label=f'positive (n={len(pos_scores)})',   color='#2ecc71', density=True)
ax.hist(neg_scores,        bins=bins, alpha=0.4, label=f'random neg (n={len(neg_scores)})', color='#95a5a6', density=True)
ax.hist(hard_neg_scores,   bins=bins, alpha=0.6, label=f'hard neg (n={len(hard_neg_scores)})', color='#e74c3c', density=True)
ax.set_title('Compatibility Score Distribution')
ax.set_xlabel('Score')
ax.set_ylabel('Density')
ax.legend(fontsize=8)
ax.axvline(0.5, color='k', linestyle='--', alpha=0.4)

# Per-family mean positive score
ax = axes[1]
fam_data = defaultdict(list)
for r in pos_val:
    fam_data[r.get('task_family', '?')].append(r['_compat_score'])
fam_sorted = sorted(fam_data.items(), key=lambda x: -np.mean(x[1]))
fam_labels = [k[:18] for k, _ in fam_sorted]
fam_means  = [np.mean(v) for _, v in fam_sorted]
fam_counts = [len(v) for _, v in fam_sorted]
bars = ax.barh(range(len(fam_labels)), fam_means,
               color=['#2ecc71' if m > 0.5 else '#e74c3c' for m in fam_means])
ax.set_yticks(range(len(fam_labels)))
ax.set_yticklabels([f'{l} (n={c})' for l, c in zip(fam_labels, fam_counts)], fontsize=7)
ax.set_xlim(0, 1)
ax.axvline(0.5, color='k', linestyle='--', alpha=0.4)
ax.set_title('Mean Compat Score by Family (positives)')
ax.set_xlabel('Mean score')

# Second-step score by true label
ax = axes[2]
ss_true_1 = [r['_ss_score'] for r in pos_val if r.get('has_second_step', 0) == 1]
ss_true_0 = [r['_ss_score'] for r in pos_val if r.get('has_second_step', 0) == 0]
bins2 = np.linspace(0, 1, 20)
if ss_true_1: ax.hist(ss_true_1, bins=bins2, alpha=0.7, label=f'true two-step (n={len(ss_true_1)})', color='#e67e22', density=True)
if ss_true_0: ax.hist(ss_true_0, bins=bins2, alpha=0.7, label=f'true one-step (n={len(ss_true_0)})', color='#3498db', density=True)
ax.set_title('Second-Step Score Distribution')
ax.set_xlabel('Predicted second-step probability')
ax.set_ylabel('Density')
ax.legend(fontsize=8)
ax.axvline(0.5, color='k', linestyle='--', alpha=0.4)

plt.tight_layout()
plt.savefig(MODEL_DIR / 'plots' / 'notebook_summary.png', dpi=130, bbox_inches='tight')
plt.show()
print('Saved: notebook_summary.png')
""")

    # ---------------------------------------------------------------- #
    # Training history
    # ---------------------------------------------------------------- #
    md("## Training History")
    code("""\
metrics_path = MODEL_DIR / 'metrics.json'
if metrics_path.exists():
    train_metrics = json.loads(metrics_path.read_text())
    history = train_metrics.get('history', [])
    epochs_logged = [h for h in history if 'val_compat_acc' in h]
    if epochs_logged:
        epochs  = [h['epoch'] for h in epochs_logged]
        aurocs  = [h.get('val_auroc', 0) for h in epochs_logged]
        accs    = [h.get('val_compat_acc', 0) for h in epochs_logged]
        losses  = [h.get('train_loss', 0) for h in history if 'train_loss' in h]

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        axes[0].plot(epochs, aurocs, 'b-o', ms=4)
        axes[0].set_title('Validation AUROC')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylim(0, 1)
        axes[0].axhline(0.5, color='k', linestyle='--', alpha=0.3)
        axes[0].grid(alpha=0.3)

        axes[1].plot(epochs, accs, 'g-o', ms=4)
        axes[1].set_title('Validation Compat Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylim(0, 1)
        axes[1].axhline(0.5, color='k', linestyle='--', alpha=0.3)
        axes[1].grid(alpha=0.3)

        all_epochs = list(range(1, len(losses) + 1))
        axes[2].plot(all_epochs, losses, 'r-', alpha=0.8, linewidth=1)
        axes[2].set_title('Training Loss')
        axes[2].set_xlabel('Epoch')
        axes[2].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(MODEL_DIR / 'plots' / 'training_history.png', dpi=130)
        plt.show()
        print(f'Final: AUROC={aurocs[-1]:.3f}  acc={accs[-1]:.3f}')
    else:
        print('No logged validation epochs found in metrics.json')
else:
    print(f'metrics.json not found at {metrics_path}')
""")

    # ---------------------------------------------------------------- #
    # Embedding analysis
    # ---------------------------------------------------------------- #
    md("## Latent Embedding Geometry")
    code("""\
emb_path = MODEL_DIR / 'embeddings.npz'
if emb_path.exists():
    data = np.load(emb_path)
    z_d = data['z_delta']
    z_s = data['z_script']
    compat_labels = data['compatible']

    pos_mask = compat_labels == 1
    neg_mask = ~pos_mask

    # Cosine similarity between z_delta and z_script for pos vs neg
    def cosine_sim(a, b):
        a_n = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)
        b_n = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-8)
        return (a_n * b_n).sum(axis=-1)

    cos_pos = cosine_sim(z_d[pos_mask], z_s[pos_mask])
    cos_neg = cosine_sim(z_d[neg_mask], z_s[neg_mask])

    print(f'Cosine similarity delta↔script:')
    print(f'  Positives:  mean={cos_pos.mean():.3f}  std={cos_pos.std():.3f}')
    print(f'  Negatives:  mean={cos_neg.mean():.3f}  std={cos_neg.std():.3f}')
    print(f'  Separation: {cos_pos.mean() - cos_neg.mean():.3f}')

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(-1, 1, 40)
    ax.hist(cos_pos, bins=bins, alpha=0.6, label=f'positive (n={pos_mask.sum()})', color='#2ecc71', density=True)
    ax.hist(cos_neg, bins=bins, alpha=0.5, label=f'negative (n={neg_mask.sum()})', color='#e74c3c', density=True)
    ax.set_xlabel('Cosine similarity (z_delta, z_script)')
    ax.set_ylabel('Density')
    ax.set_title('Latent Space Alignment')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(MODEL_DIR / 'plots' / 'cosine_alignment.png', dpi=130)
    plt.show()
else:
    print(f'embeddings.npz not found at {emb_path}')
""")

    # ---------------------------------------------------------------- #
    # Close
    # ---------------------------------------------------------------- #
    md("""\
## Interpretation Guide

| Metric | Threshold | Meaning |
|---|---|---|
| AUROC ≥ 0.85 | ✓ | Latent separates compatible from incompatible |
| Hard-neg order acc = 1.0 | ✓ | Perfect order discrimination (crop→recolor vs recolor→crop) |
| Cosine separation > 0.1 | ✓ | Delta and script vectors align in latent space |
| Family acc on delete/tile = 0 | ✗ | Needs more training pairs for rare families |
| Second-step acc < 0.7 | ✗ | Not enough two-step examples in training data |

**Kill conditions** (from PLAN7-JEPA-SIDEQUEST.md):
- Embeddings do not separate exact/near/junk → AUROC < 0.6
- Compatibility scores are flat → separation < 0.05
- Hard-neg order discrimination fails → hard_neg_order_acc < 0.8
""")

    nb["cells"] = cells
    nb_path = model_dir / "jepa_analysis.ipynb"
    nbformat.write(nb, str(nb_path))
    return nb_path


# ------------------------------------------------------------------ #
# Entry point
# ------------------------------------------------------------------ #

def main() -> None:
    parser = argparse.ArgumentParser(description="Full JEPA evaluation pipeline (~1 hour)")
    parser.add_argument("--config", type=Path,
                        default=ROOT / "configs/script/jepa_full_eval.yaml")
    parser.add_argument("--script-dataset", type=Path, default=None,
                        help="Reuse existing script pairs.jsonl (skips S1)")
    parser.add_argument("--jepa-dataset", type=Path, default=None,
                        help="Reuse existing jepa_pairs.jsonl (skips S1+S2)")
    parser.add_argument("--model-dir", type=Path, default=None,
                        help="Reuse trained model dir (skips S1+S2+S3)")
    args = parser.parse_args()

    run(
        config_path=args.config,
        script_dataset=args.script_dataset,
        jepa_dataset=args.jepa_dataset,
        model_dir=args.model_dir,
    )


if __name__ == "__main__":
    main()
