"""
JEPA compatibility model training.

Loss composition
----------------
1. BCE  on ``compatible``                  (main signal)           weight 1.0
2. Margin ranking  pos_score > neg_score   (contrastive)           weight 0.5
3. BCE  on ``has_second_step``             (auxiliary, delta only) weight 0.3
4. CE   on ``preferred_order``             (auxiliary)             weight 0.3
5. BCE  on ``repair_helpful``              (auxiliary)             weight 0.2

Positive and negative rows are mixed in each batch; the ranking loss pairs
them by sampling random (pos, neg) pairs within each batch.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim

from flex_arc.edit_script.jepa_model import (
    JEPACompatibilityModel,
    NUM_ORDER_CLASSES,
    build_model,
    order_class_index,
)
from flex_arc.utils.config import save_yaml
from flex_arc.utils.logging import make_run_dir
from flex_arc.utils.serialization import read_jsonl, write_json


# ------------------------------------------------------------------ #
# Tensor builders
# ------------------------------------------------------------------ #

def _tensorize(
    rows: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    delta_vecs  = torch.tensor([r["delta_vec"]  for r in rows], dtype=torch.float32, device=device)
    script_vecs = torch.tensor([r["script_vec"] for r in rows], dtype=torch.float32, device=device)
    compatible  = torch.tensor([float(r["compatible"])    for r in rows], dtype=torch.float32, device=device)
    second_step = torch.tensor([float(r["has_second_step"]) for r in rows], dtype=torch.float32, device=device)
    order_idx   = torch.tensor([order_class_index(str(r.get("preferred_order", "single"))) for r in rows],
                                dtype=torch.long, device=device)
    repair      = torch.tensor([float(r.get("repair_helpful", 0)) for r in rows], dtype=torch.float32, device=device)
    return {
        "delta":       delta_vecs,
        "script":      script_vecs,
        "compatible":  compatible,
        "second_step": second_step,
        "order":       order_idx,
        "repair":      repair,
    }


# ------------------------------------------------------------------ #
# Margin ranking loss helper
# ------------------------------------------------------------------ #

def _ranking_loss(
    scores: torch.Tensor,
    compatible: torch.Tensor,
    margin: float = 0.3,
) -> torch.Tensor:
    """
    Sample random (pos, neg) pairs within the batch.
    Loss = max(0, margin - score_pos + score_neg).
    """
    pos_mask = compatible.bool()
    neg_mask = ~pos_mask
    pos_idx  = pos_mask.nonzero(as_tuple=True)[0]
    neg_idx  = neg_mask.nonzero(as_tuple=True)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return torch.tensor(0.0, device=scores.device, requires_grad=True)
    # pair every pos with a random neg
    n_pairs = min(len(pos_idx), len(neg_idx), 64)
    perm_pos = pos_idx[torch.randperm(len(pos_idx), device=scores.device)[:n_pairs]]
    perm_neg = neg_idx[torch.randperm(len(neg_idx), device=scores.device)[:n_pairs]]
    s_pos = scores[perm_pos]
    s_neg = scores[perm_neg]
    return torch.clamp(margin - s_pos + s_neg, min=0.0).mean()


# ------------------------------------------------------------------ #
# Training loop
# ------------------------------------------------------------------ #

def train_jepa_model(config: dict[str, Any]) -> Path:
    """
    Train the JEPA compatibility model.

    Config keys (under ``jepa``):
      dataset_path        : path to jepa_pairs.jsonl  (required)
      hidden_dim          : encoder hidden dim          (default 64)
      latent_dim          : latent vector dim           (default 32)
      dropout             : dropout rate                (default 0.1)
      epochs              : training epochs             (default 60)
      lr                  : learning rate               (default 3e-4)
      batch_size          : batch size                  (default 256)
      margin              : ranking margin              (default 0.3)
      w_compat            : weight for compat BCE       (default 1.0)
      w_rank              : weight for ranking loss     (default 0.5)
      w_second_step       : weight for second_step BCE  (default 0.3)
      w_order             : weight for order CE         (default 0.3)
      w_repair            : weight for repair BCE       (default 0.2)
      model_output_dir    : output directory            (default outputs/jepa_models)
      model_name          : run name prefix             (default jepa_model)
    """
    jepa_cfg  = config.setdefault("jepa", {})
    dataset_path = Path(jepa_cfg["dataset_path"])
    epochs    = int(jepa_cfg.get("epochs", 60))
    lr        = float(jepa_cfg.get("lr", 3e-4))
    batch_sz  = int(jepa_cfg.get("batch_size", 256))
    margin    = float(jepa_cfg.get("margin", 0.3))
    w_compat  = float(jepa_cfg.get("w_compat",      1.0))
    w_rank    = float(jepa_cfg.get("w_rank",         0.5))
    w_second  = float(jepa_cfg.get("w_second_step",  0.3))
    w_order   = float(jepa_cfg.get("w_order",        0.3))
    w_repair  = float(jepa_cfg.get("w_repair",       0.2))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load data
    all_rows = read_jsonl(dataset_path)
    train_rows = [r for r in all_rows if r.get("jepa_split") == "train"]
    val_rows   = [r for r in all_rows if r.get("jepa_split") == "validation"]
    if not train_rows:
        raise ValueError(f"No training rows in {dataset_path}")

    train_tensors = _tensorize(train_rows, device)
    val_tensors   = _tensorize(val_rows, device) if val_rows else None
    n_train = len(train_rows)

    # Build model
    model = build_model(config).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Compute positive weight to handle class imbalance
    n_pos_train = sum(1 for r in train_rows if r.get("compatible") == 1)
    n_neg_train = len(train_rows) - n_pos_train
    pos_w = float(jepa_cfg.get("pos_weight", n_neg_train / max(1, n_pos_train)))
    pos_weight_tensor = torch.tensor([pos_w], device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    ce  = nn.CrossEntropyLoss(ignore_index=-1)

    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        # Shuffle
        perm = torch.randperm(n_train, device=device)
        epoch_losses: list[float] = []

        for start in range(0, n_train, batch_sz):
            idx = perm[start : start + batch_sz]
            delta_b  = train_tensors["delta"][idx]
            script_b = train_tensors["script"][idx]
            compat_b = train_tensors["compatible"][idx]
            ss_b     = train_tensors["second_step"][idx]
            order_b  = train_tensors["order"][idx]
            repair_b = train_tensors["repair"][idx]

            out = model(delta_b, script_b)
            compat_scores = torch.sigmoid(out["compat_logits"])

            loss_compat = bce(out["compat_logits"], compat_b)
            loss_rank   = _ranking_loss(compat_scores, compat_b, margin)

            # second_step / order / repair heads only make sense for positive rows
            # (negative rows inherit labels from a random task's script — noisy)
            pos_mask = compat_b.bool()
            bce_unw  = nn.BCEWithLogitsLoss()
            if pos_mask.sum() > 0:
                loss_ss     = bce_unw(out["second_step_logits"][pos_mask], ss_b[pos_mask])
                loss_order  = ce(out["order_logits"][pos_mask], order_b[pos_mask])
                loss_repair = bce_unw(out["repair_logits"][pos_mask], repair_b[pos_mask])
            else:
                loss_ss     = torch.tensor(0.0, device=device)
                loss_order  = torch.tensor(0.0, device=device)
                loss_repair = torch.tensor(0.0, device=device)

            loss = (
                w_compat * loss_compat
                + w_rank  * loss_rank
                + w_second * loss_ss
                + w_order  * loss_order
                + w_repair * loss_repair
            )

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_losses.append(float(loss.item()))

        scheduler.step()
        avg_loss = sum(epoch_losses) / max(1, len(epoch_losses))

        # Validation metrics every 10 epochs or at end
        if val_tensors is not None and (epoch % 10 == 0 or epoch == epochs):
            model.eval()
            with torch.no_grad():
                val_out = model(val_tensors["delta"], val_tensors["script"])
                val_compat_pred = (torch.sigmoid(val_out["compat_logits"]) > 0.5).float()
                val_compat_acc  = (val_compat_pred == val_tensors["compatible"]).float().mean().item()
                val_ss_pred     = (torch.sigmoid(val_out["second_step_logits"]) > 0.5).float()
                val_ss_acc      = (val_ss_pred == val_tensors["second_step"]).float().mean().item()
                val_order_pred  = val_out["order_logits"].argmax(dim=-1)
                val_order_acc   = (val_order_pred == val_tensors["order"]).float().mean().item()

                # AUROC: Wilcoxon-Mann-Whitney (ascending score, rank sum of positives)
                scores_np = torch.sigmoid(val_out["compat_logits"]).cpu()
                labels_np = val_tensors["compatible"].cpu()
                n_pos   = int(labels_np.sum().item())
                n_neg   = int((1 - labels_np).sum().item())
                if n_pos > 0 and n_neg > 0:
                    sorted_idx = scores_np.argsort(descending=False)  # ascending
                    sorted_labels = labels_np[sorted_idx]
                    ranks = torch.arange(1, len(scores_np) + 1, dtype=torch.float32)
                    rank_sum = float((ranks * sorted_labels).sum().item())
                    auroc = (rank_sum - n_pos * (n_pos + 1) / 2) / max(1.0, n_pos * n_neg)
                else:
                    auroc = 0.5

                rec = {
                    "epoch": epoch,
                    "train_loss": avg_loss,
                    "val_compat_acc": val_compat_acc,
                    "val_second_step_acc": val_ss_acc,
                    "val_order_acc": val_order_acc,
                    "val_auroc": auroc,
                }
                history.append(rec)
                print(
                    f"  epoch {epoch:4d}  loss={avg_loss:.4f}  "
                    f"compat_acc={val_compat_acc:.3f}  ss_acc={val_ss_acc:.3f}  "
                    f"order_acc={val_order_acc:.3f}  AUROC={auroc:.3f}"
                )
        else:
            history.append({"epoch": epoch, "train_loss": avg_loss})

    # Save
    run_dir = make_run_dir(
        jepa_cfg.get("model_output_dir", "outputs/jepa_models"),
        jepa_cfg.get("model_name", "jepa_model"),
    )
    spec = {
        "hidden_dim": int(jepa_cfg.get("hidden_dim", 64)),
        "latent_dim": int(jepa_cfg.get("latent_dim", 32)),
        "dropout":    float(jepa_cfg.get("dropout", 0.1)),
    }
    model.save(run_dir / "jepa_model.pt", spec)

    # Final metrics
    final = {}
    if history:
        last = [h for h in history if "val_compat_acc" in h]
        if last:
            final = last[-1]

    # Store embeddings for visualisation
    model.eval()
    with torch.no_grad():
        all_tensors = _tensorize(train_rows + val_rows, device)
        z_delta  = model.delta_encoder(all_tensors["delta"]).cpu().numpy()
        z_script = model.script_encoder(all_tensors["script"]).cpu().numpy()
        compat_scores = torch.sigmoid(model(all_tensors["delta"], all_tensors["script"])["compat_logits"]).cpu().numpy()

    import numpy as np
    np.savez_compressed(
        run_dir / "embeddings.npz",
        z_delta=z_delta,
        z_script=z_script,
        compat_scores=compat_scores,
        compatible=all_tensors["compatible"].cpu().numpy(),
        second_step=all_tensors["second_step"].cpu().numpy(),
        order_idx=all_tensors["order"].cpu().numpy(),
    )

    metrics = {
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "epochs": epochs,
        "final": final,
        "history": history,
    }
    write_json(run_dir / "metrics.json", metrics)
    save_yaml(run_dir / "resolved_config.yaml", config)
    print(f"\nJEPA model saved to {run_dir}")
    return run_dir
