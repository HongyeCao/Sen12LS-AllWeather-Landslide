"""Unified 31-channel all-weather training with Natural & Synthetic S2 Modality Dropout.

Implements the exact frozen Config-v2 training recipe:
  - Full-resolution UNet (31ch, widths=(16, 32, 64, 128), ~0.49M params)
  - Dynamic log-prior classifier bias initialization: b0 = log(p_train / (1 - p_train))
  - Unweighted BCEWithLogits + per-event SoftDice loss
  - AdamW (lr=1e-3, weight_decay=0.01) + CosineAnnealingLR (T_max=30, eta_min=1e-5)
  - Natural Cloud Dropout (U1, mdrop_p=0.0) or Natural + Synthetic S2 Modality Dropout
    (U2, mdrop_p=0.25, zeroing channels [8:30] per sample during training)
  - Best checkpoint selection strictly by Validation Global PR-AUC
"""

import argparse
import math
from pathlib import Path
import random
import time
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.metrics import metrics_from_probs
from src.models.unet import BinarySegmentationLoss, UNet


def freeze_rng(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random number generators for deterministic runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def apply_s2_modality_dropout(xb: torch.Tensor, mdrop_p: float) -> torch.Tensor:
    """Randomly zero out Sentinel-2 optical [8:28] and validity mask [28:30] per sample."""
    if mdrop_p <= 0.0:
        return xb
    drop_mask = torch.rand(xb.shape[0], device=xb.device) < mdrop_p
    if drop_mask.any():
        xb = xb.clone()
        xb[drop_mask, 8:30] = 0.0
    return xb


@torch.inference_mode()
def predict_probs(
    model: torch.nn.Module,
    x_tensor: torch.Tensor,
    device: torch.device,
    force_blind_s2: bool = False,
    batch_size: int = 64,
) -> torch.Tensor:
    """Run batched forward inference returning probabilities [N, H, W]."""
    model.eval()
    chunks = []
    for i in range(0, x_tensor.shape[0], batch_size):
        xb = x_tensor[i : i + batch_size].to(device=device, dtype=torch.float32, non_blocking=True)
        if force_blind_s2:
            xb[:, 8:30] = 0.0
        chunks.append(model(xb).sigmoid()[:, 0])
    return torch.cat(chunks, dim=0)


def train_unified_model(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    *,
    mdrop_p: float = 0.25,
    seed: int = 2601,
    epochs: int = 30,
    batch_size: int = 4,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    eta_min: float = 1e-5,
    widths: Tuple[int, ...] = (16, 32, 64, 128),
    device: torch.device = None,
    ckpt_path: Path = None,
) -> Dict:
    """Train a unified 31-channel full-resolution U-Net with optional S2 modality dropout."""
    freeze_rng(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    in_channels = int(train_x.shape[1])
    model = UNet(in_channels=in_channels, widths=widths).to(device)
    p_train = float(train_y.float().mean().item())
    p_train = min(max(p_train, 1e-6), 1.0 - 1e-6)
    bias_init = model.init_prior_bias(p_train)

    criterion = BinarySegmentationLoss(smooth=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=eta_min
    )
    train_loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )

    val_y_dev = val_y[:, 0].to(device)
    best_pr = -1.0
    best_ep = -1
    best_state = None
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_dice_sum = 0.0
        n_samples = 0
        for xb, yb in train_loader:
            xb = xb.to(device=device, dtype=torch.float32, non_blocking=True)
            yb = yb.to(device=device, non_blocking=True)
            xb = apply_s2_modality_dropout(xb, mdrop_p)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss, _, soft_dice = criterion(logits, yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss encountered at epoch {epoch}.")
            loss.backward()
            optimizer.step()

            bs_cur = xb.shape[0]
            tr_dice_sum += float(soft_dice.detach().item()) * bs_cur
            n_samples += bs_cur

        scheduler.step()
        val_probs = predict_probs(model, val_x, device)
        val_metrics = metrics_from_probs(val_probs, val_y_dev)
        if val_metrics["pr_auc"] > best_pr:
            best_pr = val_metrics["pr_auc"]
            best_ep = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"[Epoch {epoch:02d}/{epochs}] TrSoftDice={tr_dice_sum / max(n_samples, 1):.4f} | "
                f"Val PR-AUC={val_metrics['pr_auc']:.4f} | Val F1@0.5={val_metrics['f1']:.4f} "
                f"(Best Ep {best_ep:02d}: {best_pr:.4f})",
                flush=True,
            )

    summary = {
        "in_channels": in_channels,
        "widths": list(widths),
        "mdrop_p": float(mdrop_p),
        "seed": int(seed),
        "bias_init": float(bias_init),
        "best_epoch": int(best_ep),
        "best_val_pr_auc": float(best_pr),
        "elapsed_sec": float(time.perf_counter() - t0),
    }

    if ckpt_path is not None and best_state is not None:
        ckpt_path = Path(ckpt_path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({**summary, "weights": best_state}, ckpt_path)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Unified 31-ch All-Weather U-Net on pre-assembled .pt/.npz tensors."
    )
    parser.add_argument("--train-cache", type=Path, required=True, help="Path to train tensor cache (.pt with keys 'x', 'mask').")
    parser.add_argument("--val-cache", type=Path, required=True, help="Path to val tensor cache (.pt with keys 'x', 'mask').")
    parser.add_argument("--out-ckpt", type=Path, default=Path("outputs/u2_unified_best.pt"))
    parser.add_argument("--mdrop-p", type=float, default=0.25, help="Synthetic S2 modality dropout prob (0.0 for U1, 0.25 for U2).")
    parser.add_argument("--seed", type=int, default=2601)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    tr = torch.load(args.train_cache, map_location="cpu", weights_only=True)
    va = torch.load(args.val_cache, map_location="cpu", weights_only=True)
    summary = train_unified_model(
        tr["x"],
        tr["mask"],
        va["x"],
        va["mask"],
        mdrop_p=args.mdrop_p,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        ckpt_path=args.out_ckpt,
    )
    print(f"Training completed: {summary}")


if __name__ == "__main__":
    main()
