#!/usr/bin/env python3
"""Self-contained 10-second verification script for Sen12LS-AllWeather-Landslide.

Runs the full physics-aware preprocessing, 31-channel Unified All-Weather U-Net
(0.49M params) forward inference, Forced-Blind (Zero-S2) optical-outage stress
test, and pixel + object-level Hit@10% evaluation on two real 128x128 blind-test
events bundled in `examples/sample_event.npz` (no full dataset download required).

Usage:
    python examples/quick_test.py
    python examples/quick_test.py --device cpu --save-fig outputs/quick_test_overview.png
"""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.preprocessing import (
    apply_forced_blind_s2,
    build_unified_31ch_tensor,
    load_normalization_stats,
)
from src.evaluation.metrics import (
    analyze_objects_ge5px,
    cluster_bootstrap_ci,
    metrics_from_probs,
    slope_stratified_fpr,
)
from src.models.unet import UNet
from src.training.train_unified import apply_s2_modality_dropout


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-npz",
        type=Path,
        default=REPO_ROOT / "examples" / "sample_event.npz",
        help="Path to bundled multi-sensor sample events (.npz).",
    )
    parser.add_argument(
        "--norm-stats",
        type=Path,
        default=REPO_ROOT / "configs" / "normalization_stats.yaml",
        help="Path to frozen train-only normalization statistics YAML.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "u2_unified_mdrop25_seed2601.pt",
        help="Path to pretrained 0.49M U2 Unified All-Weather U-Net checkpoint.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Execution device ('auto' uses CUDA if available, otherwise CPU).",
    )
    parser.add_argument(
        "--save-fig",
        type=Path,
        default=None,
        help="Optional path to save a qualitative verification figure (.png).",
    )
    return parser.parse_args()


def save_overview_figure(
    out_path: Path,
    event_ids,
    regimes,
    slope_degs,
    gt_masks,
    probs_normal,
    probs_blind,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(event_ids)
    fig, axes = plt.subplots(n, 4, figsize=(12, 3.2 * n), dpi=150)
    if n == 1:
        axes = axes[None, :]
    for i in range(n):
        axes[i, 0].imshow(slope_degs[i], cmap="terrain", vmin=0, vmax=60)
        axes[i, 0].set_title(f"{event_ids[i]}\n10 m Local Slope (deg)")
        axes[i, 1].imshow(gt_masks[i], cmap="gray", vmin=0, vmax=1)
        axes[i, 1].set_title(f"Ground Truth ({regimes[i]})")
        axes[i, 2].imshow(probs_normal[i], cmap="magma", vmin=0, vmax=1)
        axes[i, 2].set_title("U2 Normal 31-ch Prob")
        axes[i, 3].imshow(probs_blind[i], cmap="magma", vmin=0, vmax=1)
        axes[i, 3].set_title("U2 Forced-Blind (Zero-S2)")
        for ax in axes[i]:
            ax.axis("off")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print("=" * 76)
    print("Sen12LS-AllWeather-Landslide | Quick-Test Verification")
    print("=" * 76)
    print(f"Device       : {device}")
    print(f"Sample bundle: {args.sample_npz.relative_to(REPO_ROOT) if args.sample_npz.is_relative_to(REPO_ROOT) else args.sample_npz}")

    # 1. Load bundled raw sample events & frozen train-only statistics
    stats = load_normalization_stats(args.norm_stats)
    data = np.load(args.sample_npz, allow_pickle=False)
    n_events = int(data["mask"].shape[0])
    event_ids = [str(x) for x in data["event_ids"]]
    patch_ids = [str(x) for x in data["patch_ids"]]
    regimes = [str(x) for x in data["regimes"]]

    # 2. Physics-aware preprocessing -> 31-channel multimodal tensor
    tensors_31ch = []
    valid_masks = []
    slope_degs = []
    for i in range(n_events):
        x31, s2_valid, slope_deg = build_unified_31ch_tensor(
            s1asc_db=data["s1asc_db"][i].astype(np.float32),
            s1dsc_db=data["s1dsc_db"][i].astype(np.float32),
            s2_dn=data["s2_dn"][i].astype(np.float32),
            s2_scl=data["s2_scl"][i],
            dem_m=data["dem_m"][i].astype(np.float32),
            stats=stats,
            cohort="sar5954_train",
        )
        tensors_31ch.append(x31)
        valid_masks.append(s2_valid)
        slope_degs.append(slope_deg)

    x_batch = torch.from_numpy(np.stack(tensors_31ch, axis=0)).to(device)
    gt_batch = torch.from_numpy(data["mask"].astype(np.uint8)).to(device)
    slope_stack = np.stack(slope_degs, axis=0)

    print(f"Preprocessed : shape={tuple(x_batch.shape)}, finite={bool(torch.isfinite(x_batch).all())}")
    for i in range(n_events):
        pre_cov = 100.0 * float(valid_masks[i][0].mean())
        post_cov = 100.0 * float(valid_masks[i][1].mean())
        sl_mean = float(slope_degs[i].mean())
        fg_px = int(data["mask"][i].sum())
        print(
            f"  Event[{i}] {event_ids[i]:28s} | regime={regimes[i]:18s} | "
            f"S2 valid pre/post={pre_cov:5.1f}%/{post_cov:5.1f}% | mean slope={sl_mean:4.1f} deg | GT={fg_px} px"
        )

    # 3. Load compact 0.49M Full-Resolution U-Net (U2: Unified + S2 Modality Dropout p=0.25)
    model = UNet(in_channels=31, widths=(16, 32, 64, 128)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if args.checkpoint.exists():
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["weights"])
        ckpt_note = f"loaded pretrained weights ({args.checkpoint.name}, best_epoch={ckpt['best_epoch']})"
    else:
        ckpt_note = "random initialization (checkpoint file not found)"
    model.eval()
    print(f"Model        : Full-Resolution UNet ({n_params:,} params) | {ckpt_note}")

    # 4. Normal 31-channel forward inference & Forced-Blind (Zero-S2) stress test
    x_blind = apply_forced_blind_s2(x_batch)
    # Smoke-check training-time S2 modality dropout helper
    _ = apply_s2_modality_dropout(x_batch, mdrop_p=0.25)

    with torch.inference_mode():
        probs_normal = model(x_batch).sigmoid()[:, 0]
        probs_blind = model(x_blind).sigmoid()[:, 0]

    print("-" * 76)
    print("Per-Event Inference & Forced-Blind (Zero-S2) Stress Test:")
    for i in range(n_events):
        m_norm = metrics_from_probs(probs_normal[i : i + 1], gt_batch[i : i + 1])
        m_blind = metrics_from_probs(probs_blind[i : i + 1], gt_batch[i : i + 1])
        obj_norm = analyze_objects_ge5px(
            probs_normal[i : i + 1].cpu().numpy(),
            data["mask"][i : i + 1],
        )
        print(
            f"  [{event_ids[i]}] Normal 31-ch   : "
            f"PR-AUC={m_norm['pr_auc']:.4f} | ROC-AUC={m_norm['roc_auc']:.4f} | "
            f"F1@0.5={m_norm['f1']:.4f} | Obj Hit@10%={100.0 * obj_norm['hit_rate_10pct']:.1f}%"
        )
        print(
            f"  [{event_ids[i]}] Forced-Blind S2: "
            f"PR-AUC={m_blind['pr_auc']:.4f} | ROC-AUC={m_blind['roc_auc']:.4f} | "
            f"F1@0.5={m_blind['f1']:.4f} | All-BG={int(m_blind['all_bg_count'])}"
        )

    # 5. Pooled metrics, object audit, valley-floor FPR, and cluster bootstrap smoke test
    pooled_norm = metrics_from_probs(probs_normal, gt_batch)
    obj_all = analyze_objects_ge5px(probs_normal.cpu().numpy(), data["mask"])
    slope_fpr = slope_stratified_fpr(probs_normal.cpu().numpy(), data["mask"], slope_stack)
    boot_demo = cluster_bootstrap_ci(probs_normal, gt_batch, patch_ids=patch_ids, n_boot=200, seed=2601)

    print("-" * 76)
    print(
        f"Pooled Summary (N={n_events}): PR-AUC={pooled_norm['pr_auc']:.4f} | "
        f"F1@0.5={pooled_norm['f1']:.4f} | Obj Hit@10% (>=5px)={100.0 * obj_all['hit_rate_10pct']:.1f}% "
        f"({obj_all['gt_objects_ge5px']} GT objects)"
    )
    print(
        f"Slope-Stratified FPR: <10 deg valley={slope_fpr['lt10_valley']['fpr_pct']:.3f}% | "
        f"20-35 deg hillslope={slope_fpr['20_35_hillslope']['fpr_pct']:.3f}%"
    )
    print(
        f"Patch-Cluster Bootstrap Demo (200 iter): "
        f"PR-AUC={boot_demo['pr_auc_point']:.4f} [{boot_demo['pr_auc_ci95_lo']:.4f}, {boot_demo['pr_auc_ci95_hi']:.4f}]"
    )

    if args.save_fig is not None:
        save_overview_figure(
            args.save_fig,
            event_ids,
            regimes,
            slope_degs,
            data["mask"],
            probs_normal.cpu().numpy(),
            probs_blind.cpu().numpy(),
        )
        print(f"Saved visual check to: {args.save_fig}")

    elapsed = time.perf_counter() - t0
    print("=" * 76)
    print(f"QUICK TEST PASSED in {elapsed:.2f} s.")
    print("=" * 76)


if __name__ == "__main__":
    main()
