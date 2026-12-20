"""Exact pixel-level, patch-cluster bootstrap, object-level, and slope-FPR evaluation.

Implements the zero-leakage evaluation metrics reported in the paper:
  - Exact Global Pixel PR-AUC and ROC-AUC (GPU/CPU PyTorch exact sort & trapezoidal integration)
  - Fixed-threshold Pooled F1@0.5, Precision, Recall, Foreground IoU, and All-BG omissions
  - 1,000-iteration patch-level cluster bootstrap 95% confidence intervals (accounting for
    multi-date spatial correlation within identical 128x128 patches)
  - Object-level 8-connected landslide hit rates (Hit@10% and Hit@25%, >=5 px / 500 m^2 MMU),
    size-bin breakdown (<1 ha, 1-5 ha, >5 ha), false-alarm density (FA/km^2), and event-level
    landslide area Pearson correlation r
  - Slope-stratified false-positive rate (FPR) attribution (<10, 10-20, 20-35, >35 deg)
"""

from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import label as cc_label
import torch

STRUCT_8 = np.ones((3, 3), dtype=np.int32)
PATCH_AREA_KM2 = 1.6384  # 128 * 128 pixels at 10 m x 10 m resolution


def exact_pr_roc(probs_1d: torch.Tensor, labels_1d: torch.Tensor) -> Tuple[float, float]:
    """Compute exact step-wise PR-AUC (Average Precision) and ROC-AUC on CPU or GPU."""
    n = probs_1d.numel()
    y = labels_1d.to(dtype=torch.float64)
    total_pos = float(y.sum().item())
    total_neg = float(n - total_pos)
    if total_pos == 0.0 or total_neg == 0.0:
        return 0.0, 0.5

    p_sorted, order = torch.sort(probs_1d, descending=True)
    y_sorted = y[order]
    tp_cum = torch.cumsum(y_sorted, dim=0)
    fp_cum = torch.cumsum(1.0 - y_sorted, dim=0)

    diff_idx = torch.nonzero(p_sorted[1:] != p_sorted[:-1], as_tuple=False).squeeze(-1)
    last_idx = torch.tensor([n - 1], dtype=torch.long, device=probs_1d.device)
    distinct = torch.cat([diff_idx, last_idx]) if diff_idx.numel() > 0 else last_idx

    tps = tp_cum[distinct]
    fps = fp_cum[distinct]
    prec = tps / (tps + fps)
    rec = tps / total_pos
    rec_prev = torch.cat([torch.zeros(1, dtype=torch.float64, device=probs_1d.device), rec[:-1]])
    pr_auc = float(((rec - rec_prev) * prec).sum().item())

    tpr = torch.cat([torch.zeros(1, dtype=torch.float64, device=probs_1d.device), tps / total_pos])
    fpr = torch.cat([torch.zeros(1, dtype=torch.float64, device=probs_1d.device), fps / total_neg])
    roc_auc = float(torch.trapezoid(tpr, fpr).item())
    return pr_auc, roc_auc


def metrics_from_probs(
    probs: torch.Tensor,
    gt_u8: torch.Tensor,
    threshold: float = 0.5,
    compute_macro: bool = False,
) -> Dict[str, float]:
    """Compute pooled pixel-level segmentation metrics from predicted probabilities [N, H, W]."""
    n = int(probs.shape[0])
    pr_auc, roc_auc = exact_pr_roc(probs.reshape(-1), gt_u8.reshape(-1))
    pred = probs >= threshold
    gb = gt_u8.bool()
    tp = int((pred & gb).sum().item())
    fp = int((pred & ~gb).sum().item())
    fn = int((~pred & gb).sum().item())

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2.0 * tp / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fg_iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    all_bg = int((pred.flatten(1).sum(dim=1) == 0).sum().item())

    out: Dict[str, float] = {
        "events": n,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "fg_iou": fg_iou,
        "all_bg_count": all_bg,
    }
    if compute_macro:
        ev_aps, ev_f1s = [], []
        for i in range(n):
            ev_aps.append(exact_pr_roc(probs[i].reshape(-1), gt_u8[i].reshape(-1))[0])
            pi, gi = pred[i], gb[i]
            tpi = int((pi & gi).sum().item())
            fpi = int((pi & ~gi).sum().item())
            fni = int((~pi & gi).sum().item())
            ev_f1s.append(2.0 * tpi / (2.0 * tpi + fpi + fni) if (2 * tpi + fpi + fni) else 0.0)
        out["macro_pr_auc"] = float(np.mean(ev_aps))
        out["macro_f1"] = float(np.mean(ev_f1s))
    return out


def cluster_bootstrap_ci(
    probs: torch.Tensor,
    gt_u8: torch.Tensor,
    patch_ids: Sequence[str],
    n_boot: int = 1000,
    seed: int = 20261127,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute patch-level cluster bootstrap 95% CIs for Global PR-AUC and Pooled F1."""
    device = probs.device
    n_ev, h, w = probs.shape
    hw = h * w

    patch_to_evs: Dict[str, List[int]] = defaultdict(list)
    for i, pid in enumerate(patch_ids):
        patch_to_evs[str(pid)].append(i)
    patch_ev_lists = [patch_to_evs[p] for p in sorted(patch_to_evs)]
    n_patches = len(patch_ev_lists)

    ev_to_patch = np.empty(n_ev, dtype=np.int64)
    for p_i, evs in enumerate(patch_ev_lists):
        for e in evs:
            ev_to_patch[e] = p_i

    pred_bin = probs >= threshold
    gb = gt_u8.bool()
    ev_tp = (pred_bin & gb).flatten(1).sum(dim=1).cpu().numpy().astype(np.float64)
    ev_fp = (pred_bin & ~gb).flatten(1).sum(dim=1).cpu().numpy().astype(np.float64)
    ev_fn = (~pred_bin & gb).flatten(1).sum(dim=1).cpu().numpy().astype(np.float64)

    p_tp = np.array([ev_tp[evs].sum() for evs in patch_ev_lists], dtype=np.float64)
    p_fp = np.array([ev_fp[evs].sum() for evs in patch_ev_lists], dtype=np.float64)
    p_fn = np.array([ev_fn[evs].sum() for evs in patch_ev_lists], dtype=np.float64)

    probs_1d = probs.reshape(-1)
    y_1d = gt_u8.reshape(-1).to(dtype=torch.float32)
    pix_patch = torch.tensor(ev_to_patch, dtype=torch.long, device=device).repeat_interleave(hw)

    p_sorted, order = torch.sort(probs_1d, descending=True)
    y_sorted = y_1d[order]
    ny_sorted = 1.0 - y_sorted
    patch_sorted = pix_patch[order]

    diff_idx = torch.nonzero(p_sorted[1:] != p_sorted[:-1], as_tuple=False).squeeze(-1)
    last_idx = torch.tensor([probs_1d.numel() - 1], dtype=torch.long, device=device)
    distinct = torch.cat([diff_idx, last_idx]) if diff_idx.numel() > 0 else last_idx

    rng = np.random.default_rng(seed)
    pr_vals = np.empty(n_boot, dtype=np.float64)
    f1_vals = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        sampled = rng.integers(0, n_patches, size=n_patches)
        counts = np.bincount(sampled, minlength=n_patches).astype(np.float64)
        tp_b = float(np.dot(counts, p_tp))
        fp_b = float(np.dot(counts, p_fp))
        fn_b = float(np.dot(counts, p_fn))
        denom_f1 = 2.0 * tp_b + fp_b + fn_b
        f1_vals[b] = (2.0 * tp_b / denom_f1) if denom_f1 > 0 else 0.0

        w_p = torch.from_numpy(counts.astype(np.float32)).to(device)
        w_pix = w_p[patch_sorted]
        tp_cum = torch.cumsum(w_pix * y_sorted, dim=0, dtype=torch.float64)
        fp_cum = torch.cumsum(w_pix * ny_sorted, dim=0, dtype=torch.float64)
        tps, fps = tp_cum[distinct], fp_cum[distinct]
        total_pos = float(tps[-1].item())
        if total_pos <= 0.0:
            pr_vals[b] = 0.0
        else:
            denom = tps + fps
            nz = denom > 0
            tps_v, denom_v = tps[nz], denom[nz]
            prec = tps_v / denom_v
            rec = tps_v / total_pos
            rec_prev = torch.cat([torch.zeros(1, dtype=torch.float64, device=device), rec[:-1]])
            pr_vals[b] = float(((rec - rec_prev) * prec).sum().item())

    pt_pr, _ = exact_pr_roc(probs_1d, gt_u8.reshape(-1))
    pt_f1 = metrics_from_probs(probs, gt_u8, threshold=threshold)["f1"]
    return {
        "n_events": n_ev,
        "n_unique_patches": n_patches,
        "n_boot": n_boot,
        "pr_auc_point": pt_pr,
        "pr_auc_ci95_lo": float(np.percentile(pr_vals, 2.5)),
        "pr_auc_ci95_hi": float(np.percentile(pr_vals, 97.5)),
        "f1_point": pt_f1,
        "f1_ci95_lo": float(np.percentile(f1_vals, 2.5)),
        "f1_ci95_hi": float(np.percentile(f1_vals, 97.5)),
    }


def analyze_objects_ge5px(
    probs_np: np.ndarray,
    gt_np: np.ndarray,
    threshold: float = 0.5,
    min_pixels: int = 5,
) -> Dict[str, float]:
    """Evaluate 8-connected object-level Hit@10%/Hit@25%, FA/km^2, and area Pearson r."""
    pred_bin = np.asarray(probs_np) >= threshold
    gt_bin = np.asarray(gt_np) > 0
    n_ev = int(gt_bin.shape[0])
    total_km2 = n_ev * PATCH_AREA_KM2

    tot_gt = hit10 = hit25 = tot_pr = fa_pr = 0
    b_tot = {"lt100": 0, "100_500": 0, "gt500": 0}
    b_h10 = {"lt100": 0, "100_500": 0, "gt500": 0}
    ev_gt_ha = np.empty(n_ev, dtype=np.float64)
    ev_pr_ha = np.empty(n_ev, dtype=np.float64)

    for i in range(n_ev):
        g_i, p_i = gt_bin[i], pred_bin[i]
        g_lbl, n_g = cc_label(g_i, structure=STRUCT_8)
        p_lbl, n_p = cc_label(p_i, structure=STRUCT_8)

        if n_p > 0:
            p_sizes = np.bincount(p_lbl.ravel())
            keep_p = p_sizes >= min_pixels
            keep_p[0] = False
            p_filt = keep_p[p_lbl]
        else:
            p_sizes = np.array([0])
            p_filt = p_i

        gt_pix = 0
        if n_g > 0:
            g_sizes = np.bincount(g_lbl.ravel())
            for cid in range(1, n_g + 1):
                sz = int(g_sizes[cid])
                if sz < min_pixels:
                    continue
                gt_pix += sz
                tot_gt += 1
                ov = int(np.count_nonzero((g_lbl == cid) & p_filt))
                frac = ov / sz
                bk = "lt100" if sz < 100 else ("100_500" if sz <= 500 else "gt500")
                b_tot[bk] += 1
                if frac >= 0.10:
                    hit10 += 1
                    b_h10[bk] += 1
                if frac >= 0.25:
                    hit25 += 1

        pr_pix = 0
        if n_p > 0:
            for cid in range(1, n_p + 1):
                sz = int(p_sizes[cid])
                if sz < min_pixels:
                    continue
                pr_pix += sz
                tot_pr += 1
                if not np.any((p_lbl == cid) & g_i):
                    fa_pr += 1

        ev_gt_ha[i] = gt_pix * 0.01  # 1 pixel = 100 m^2 = 0.01 ha
        ev_pr_ha[i] = pr_pix * 0.01

    if n_ev >= 2 and np.std(ev_gt_ha) > 0 and np.std(ev_pr_ha) > 0:
        r_val = float(np.corrcoef(ev_gt_ha, ev_pr_ha)[0, 1])
    else:
        r_val = float("nan")
    bias_pct = (
        100.0 * (ev_pr_ha.sum() - ev_gt_ha.sum()) / ev_gt_ha.sum()
        if ev_gt_ha.sum() > 0
        else 0.0
    )

    return {
        "events": n_ev,
        "gt_objects_ge5px": tot_gt,
        "hit_rate_10pct": hit10 / tot_gt if tot_gt else 0.0,
        "hit_rate_25pct": hit25 / tot_gt if tot_gt else 0.0,
        "hit10_lt100": b_h10["lt100"] / b_tot["lt100"] if b_tot["lt100"] else float("nan"),
        "hit10_100_500": b_h10["100_500"] / b_tot["100_500"] if b_tot["100_500"] else float("nan"),
        "hit10_gt500": b_h10["gt500"] / b_tot["gt500"] if b_tot["gt500"] else float("nan"),
        "false_alarms_per_km2": fa_pr / total_km2 if total_km2 > 0 else 0.0,
        "obj_precision": (tot_pr - fa_pr) / tot_pr if tot_pr else 0.0,
        "area_pearson_r": r_val,
        "area_rel_bias_pct": bias_pct,
    }


def slope_stratified_fpr(
    probs_np: np.ndarray,
    gt_np: np.ndarray,
    slope_deg_np: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Dict[str, float]]:
    """Compute false-positive rate (FPR) and FP share across geophysical slope zones."""
    pred = np.asarray(probs_np) >= threshold
    neg = np.asarray(gt_np) == 0
    slope = np.asarray(slope_deg_np)
    fp_all = pred & neg
    total_fp = int(fp_all.sum())

    bins = [
        ("lt10_valley", slope < 10.0),
        ("10_20_gentle", (slope >= 10.0) & (slope < 20.0)),
        ("20_35_hillslope", (slope >= 20.0) & (slope <= 35.0)),
        ("gt35_steep", slope > 35.0),
    ]
    out: Dict[str, Dict[str, float]] = {}
    for name, mask in bins:
        neg_bin = int((neg & mask).sum())
        fp_bin = int((fp_all & mask).sum())
        out[name] = {
            "neg_pixels": neg_bin,
            "fp_pixels": fp_bin,
            "fpr_pct": 100.0 * fp_bin / neg_bin if neg_bin > 0 else 0.0,
            "fp_share_pct": 100.0 * fp_bin / total_fp if total_fp > 0 else 0.0,
        }
    return out
