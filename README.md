# Sen12LS-AllWeather-Landslide

Official open-source PyTorch implementation accompanying:

> **Uncovering Clear-Sky Bias and Altitude Shortcuts in Multi-Sensor Landslide Mapping: Toward Unified All-Weather Detection with Elevation-Invariant Slope Priors**
> Hongye Cao (*Computers & Geosciences*, 2026)

---

## 1. Overview & Citation

This repository provides the reproducible, leak-free event-level codebase, physics-aware multi-sensor preprocessing pipeline, unified all-weather segmentation models, and cryptographic split/artifact manifests for our global audit of the **Sen12Landslides** dataset (11 inventories, 5,954 polygon-derived landslide events across four continents).

Key methodological components implemented here:
- **Physics-aware preprocessing (`src/data/preprocessing.py`)**: Sentinel-1 dual-orbit VV/VH backscatter clipping to `[-35, 0] dB` (removing `-50 dB` noise-floor spikes), Sentinel-2 10-band reflectance scaling with explicit 2-channel binary validity masks (`[pre_valid, post_valid]`), and elevation-invariant 10 m finite-difference local slope derived from raw DEM.
- **Compact full-resolution backbone (`src/models/unet.py`) & cross-architecture baseline (`src/models/resnet34_unet.py`)**: A `0.49M`-parameter full-resolution 2D U-Net preserving native 10 m (`128x128`) skip pathways for `<1 ha` scars, alongside the `24.45M`-parameter ImageNet-pretrained `ResNet34-UNet` verification model.
- **Unified all-weather training (`src/training/train_unified.py`)**: Single 31-channel multimodal network trained across all 3,790 all-weather events (`SAR_5954`) using Natural Cloud Dropout (`U1`) and Synthetic Sentinel-2 Modality Dropout (`U2`, `p = 0.25`), dynamic log-prior classifier bias initialization, and unweighted `BCEWithLogits + SoftDice` loss.
- **Zero-leakage evaluation (`src/evaluation/metrics.py`)**: Exact Global Pixel PR-AUC/ROC-AUC, fixed-threshold F1@0.5, 1,000-iteration patch-level cluster bootstrap 95% CIs, 8-connected object-level `Hit@10%` / `Hit@25%` (`>= 5 px` / `500 m^2` MMU), event-level area Pearson `r`, and slope-stratified false-positive rate (FPR) attribution.

If you use this code or split manifests in your research, please cite:

```bibtex
@article{cao2026sen12ls_allweather,
  author  = {Cao, Hongye},
  title   = {Uncovering Clear-Sky Bias and Altitude Shortcuts in Multi-Sensor Landslide Mapping: Toward Unified All-Weather Detection with Elevation-Invariant Slope Priors},
  journal = {Computers \& Geosciences},
  year    = {2026},
  note    = {Code repository: https://github.com/HongyeCao/Sen12LS-AllWeather-Landslide}
}
```

---

## 2. Repository Structure

```text
Sen12LS-AllWeather-Landslide/
├── LICENSE                                  # MIT License (Copyright 2026 Hongye Cao)
├── README.md                                # Project overview, quick-test, and reproduction guide
├── requirements.txt                         # Minimal Python dependencies
├── configs/
│   ├── config_v2.yaml                       # Frozen benchmark configuration (Config-v2)
│   └── normalization_stats.yaml             # Frozen train-only SAR, S2, DEM, and Slope statistics
├── src/
│   ├── models/
│   │   ├── unet.py                          # 0.49M Full-Resolution U-Net + BCE/SoftDice loss
│   │   └── resnet34_unet.py                 # 24.45M ImageNet-pretrained ResNet34-UNet
│   ├── data/
│   │   └── preprocessing.py                 # SAR [-35,0] dB clip, S2 valid masks, 10 m slope, 31-ch assembly
│   ├── training/
│   │   └── train_unified.py                 # Unified 31-ch training with Natural/Synthetic S2 Dropout
│   └── evaluation/
│       └── metrics.py                       # PR/ROC, 1,000x cluster bootstrap, object Hit@10%, slope FPR
├── manifests/
│   ├── README.md                            # Manifest schema and SHA-256 verification guide
│   ├── event_split_manifest.csv             # Sanitized event-level splits (PATCH_4392/SAR_5954/COMMON_1282)
│   ├── benchmark_views_summary.csv          # 11-inventory cohort summary matching Table 1
│   └── final_artifacts_sha256.txt           # SHA-256 integrity manifest for frozen paper artifacts
├── checkpoints/
│   └── u2_unified_mdrop25_seed2601.pt       # Pretrained 0.49M U2 Unified All-Weather checkpoint (~1.9 MB)
└── examples/
    ├── sample_event.npz                     # 2 real 128x128 blind-test patches (clear-sky + 100% cloudy)
    └── quick_test.py                        # Self-contained 10-second verification script
```

---

## 3. Environment & Installation

Tested with Python `>= 3.9` and PyTorch `>= 2.0` on both CPU and CUDA GPUs. A standard CPU workstation is sufficient for the quick-test example; a CUDA-capable GPU is recommended for full 30-epoch training across all 3,790 events.

```bash
git clone https://github.com/HongyeCao/Sen12LS-AllWeather-Landslide.git
cd Sen12LS-AllWeather-Landslide
pip install -r requirements.txt
```

---

## 4. Quick Test (10-Second Verification)

No full satellite dataset download is required to verify the installation and full inference pipeline. The bundled `examples/sample_event.npz` (~883 KB) contains two real `128x128` multi-sensor blind-test patches (one clear-sky Chimanimani event and one 100% cloud-obscured Hokkaido seismic event). Running `examples/quick_test.py` executes:

1. Raw-to-tensor physics-aware preprocessing (`[-35, 0] dB` SAR clipping + z-score, Sentinel-2 reflectance + 2-channel explicit validity masks, 10 m finite-difference local slope from raw DEM -> `[2, 31, 128, 128]`).
2. Pretrained `0.49M` Full-Resolution U-Net (`U2`) forward inference under normal 31-channel inputs.
3. Zero-retraining **Forced-Blind (Zero-S2)** stress test (artificially zeroing channels `[8:30]`).
4. Pixel-level PR-AUC/ROC-AUC/F1@0.5, object-level `Hit@10%` (`>= 5 px` MMU), `<10 deg` valley-floor FPR, and patch-cluster bootstrap CI verification.

Run on CPU (completes in `< 1 s`) or automatically on GPU:

```bash
python examples/quick_test.py --device cpu
```

Optional: save a qualitative verification PNG (`--save-fig outputs/quick_test_overview.png`):

```bash
python examples/quick_test.py --device cpu --save-fig outputs/quick_test_overview.png
```

### Expected Output

```text
============================================================================
Sen12LS-AllWeather-Landslide | Quick-Test Verification
============================================================================
Device       : cpu
Sample bundle: examples/sample_event.npz
Preprocessed : shape=(2, 31, 128, 128), finite=True
  Event[0] chimanimani_1875:2019-03-15  | regime=clear_sky          | S2 valid pre/post=100.0%/ 97.3% | mean slope=20.7 deg | GT=448 px
  Event[1] hokkaido_900:2018-09-06      | regime=cloud_obscured_sar | S2 valid pre/post=  0.0%/  0.0% | mean slope=25.7 deg | GT=2988 px
Model        : Full-Resolution UNet (492,033 params) | loaded pretrained weights (u2_unified_mdrop25_seed2601.pt, best_epoch=20)
----------------------------------------------------------------------------
Per-Event Inference & Forced-Blind (Zero-S2) Stress Test:
  [chimanimani_1875:2019-03-15] Normal 31-ch   : PR-AUC=0.9175 | ROC-AUC=0.9971 | F1@0.5=0.8116 | Obj Hit@10%=100.0%
  [chimanimani_1875:2019-03-15] Forced-Blind S2: PR-AUC=0.0751 | ROC-AUC=0.7766 | F1@0.5=0.1324 | All-BG=0
  [hokkaido_900:2018-09-06] Normal 31-ch   : PR-AUC=0.6846 | ROC-AUC=0.8761 | F1@0.5=0.6170 | Obj Hit@10%=78.9%
  [hokkaido_900:2018-09-06] Forced-Blind S2: PR-AUC=0.6846 | ROC-AUC=0.8761 | F1@0.5=0.6170 | All-BG=0
----------------------------------------------------------------------------
Pooled Summary (N=2): PR-AUC=0.7156 | F1@0.5=0.6436 | Obj Hit@10% (>=5px)=85.2% (27 GT objects)
Slope-Stratified FPR: <10 deg valley=3.528% | 20-35 deg hillslope=4.390%
Patch-Cluster Bootstrap Demo (200 iter): PR-AUC=0.7156 [0.6846, 0.9175]
============================================================================
QUICK TEST PASSED in 0.21 s.
============================================================================
```

---

## 5. Full Dataset Preparation & Benchmark Reproduction

1. **Obtain raw imagery**: Download the public **Sen12Landslides** dataset (Höhn et al., 2025) and organize the harmonized NetCDF files under `<DATA_ROOT>/{s1asc,s1dsc,s2}/` matching the relative filenames in `manifests/event_split_manifest.csv`.
2. **Apply leak-free event splits**: Filter `manifests/event_split_manifest.csv` by:
   - `sar_extension == True` for the full all-weather benchmark **SAR_5954** (`3,790` Train / `999` Val / `1,165` Test),
   - `five_group_common == True` for the clear-sky subset **COMMON_1282** (`799` Train / `219` Val / `264` Test),
   - `patch_level == True` for the **PATCH_4392** spatial group partition.
3. **Preprocess & cache 31-channel tensors**: Use `src.data.preprocessing.build_unified_31ch_tensor` together with the frozen train-only statistics in `configs/normalization_stats.yaml` to construct `{train,val,test}` tensor caches (`{"x": float16 [N, 31, 128, 128], "mask": uint8 [N, 1, 128, 128]}`).
4. **Train Unified All-Weather models (`U1` / `U2`)**:
   ```bash
   # U1: Natural Cloud Dropout (mdrop_p = 0.0)
   python -m src.training.train_unified \
       --train-cache data/sar5954_train_31ch.pt \
       --val-cache data/sar5954_val_31ch.pt \
       --mdrop-p 0.0 --seed 2601 --epochs 30 --batch-size 4 --lr 1e-3 \
       --out-ckpt outputs/u1_seed2601_best.pt

   # U2: Natural + Synthetic S2 Modality Dropout (mdrop_p = 0.25)
   python -m src.training.train_unified \
       --train-cache data/sar5954_train_31ch.pt \
       --val-cache data/sar5954_val_31ch.pt \
       --mdrop-p 0.25 --seed 2601 --epochs 30 --batch-size 4 --lr 1e-3 \
       --out-ckpt outputs/u2_seed2601_best.pt
   ```
   Replicate across seeds `{2601, 2602, 2603}` and evaluate frozen validation-selected checkpoints once on the held-out blind test split using `src.evaluation.metrics` (`metrics_from_probs`, `cluster_bootstrap_ci(..., n_boot=1000)`, `analyze_objects_ge5px`, and `slope_stratified_fpr`).

---

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Hongye Cao.
