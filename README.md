# Traffic Sign Recognition — Classical CV + Classical ML Pipeline

Given a cropped image of a German traffic sign, this system predicts one of **5 classes**.
It uses **only classical image processing and classical machine learning** (OpenCV, scikit-image, scikit-learn, NumPy) — **zero deep learning and zero pretrained neural networks**.

| Class | Sign | What it looks like |
|:---:|---|---|
| 0 | Speed limit 20 | Red ring, white inside, `"20"` |
| 1 | Speed limit 30 | Red ring, white inside, `"30"` |
| 2 | No heavy trucks | Red ring, white inside, red truck + black car |
| 3 | Priority at next intersection | Red-bordered triangle, black cross |
| 4 | Go straight | Solid blue circle, white upward arrow |

---

## 0. Team
| Name | Code |
| :--- | :--- |
| Emad Adham | 91240486 |
| Omar Ahmed | 91240494 |
| Omar Abdelaziz | 91240513 |
| Mohamed Amir | 91240638 |

---

## 1. Quick Start

```bash
pip install -r requirements.txt          # Python 3.13, CPU only
python predict.py --input-dir <folder_with_png_images> --output-csv predictions.csv
```

- Reads **only** `.png` files in `--input-dir` (ignores everything else).
- Writes `predictions.csv` with header `file_name,class` and one integer class (`0–4`) per `.png` file.
- Loads the pre-trained pickle-free NumPy bundle from `models/v7/model.npz` (62.61 MB / 59.71 MiB, float16-compressed support vectors with 100.00% Sklearn equivalence). Never trains or accesses the network at inference time, and produces byte-for-byte identical outputs across repeated runs.

---

## 2. Repository Layout

```text
predict.py                 # Grading entry point (inference only, strict CSV contract)
train.py                   # Retrains the hybrid + specialist ensemble & exports models/v7/model.npz
requirements.txt           # Exact pinned Python 3.13 CPU dependencies
models/v7/model.npz        # Pure-NumPy bundle: 3 RBF-SVMs + 2 HistGBs + Binary 20/30 Specialist
pre/pipeline.py            # Core classical image restoration helpers
src/dataset.py             # Track-aware train/test split (prevents frame leakage)
src/v7/
    preprocessing_v7.py    # 3 complementary 48x48 views + gated chroma tight-crop
    v7_modules.py          # Noise estimator, line/isotropic Wiener deblur, ellipse rectify, LPQ
    features_v7.py         # 3,404-D classical feature extractor + Split-PCA index groups
    degradations.py        # Synthetic camera defects for training augmentation only
    extract_features.py    # Extracts 3-view clean + stratified degraded features from 0..4
    train_v7.py            # Group scaling, Split-PCA, 3 RBF-SVMs, 2 HistGBs, Binary 0/1 Specialist
    eval_harness.py        # Weighted/Macro F1, track-clustered bootstrap CIs, reporting
    svm_export.py          # Exports & runs SVMs + HistGB trees + Binary Specialist in NumPy only
    infer.py               # Hybrid fusion + gated 3-view tight-crop + confidence-gated TTA
    robust_io.py           # Safe image loading (grayscale / RGBA / 16-bit / unicode) + CSV writer
```

---

## 3. How the Pipeline Works (Simple Step-by-Step)

Think of the pipeline as **three specialist eyes** cleaning each sign in different ways, extracting rich classical features, combining two complementary classical ML families (**kernel RBF-SVMs** + **gradient-boosted decision trees**), and refining close `"20"` vs. `"30"` calls with a **dedicated inner-digit specialist**:

```text
 Input PNG image
    │
    ▼
 1. Preprocessing (3 Views @ 48×48)
    ├── V_light : noise-gated impulse clean → damped white balance → dark-lift stretch → noise-gated CLAHE/bilateral
    ├── V_flat  : noise-gated impulse clean → 2-scale log Retinex (kills shadows & glare) → gentle CLAHE
    └── V_gated : chroma-ellipse rectify → noise-gated denoise → directional OR isotropic Gaussian Wiener deblur
    │
    ▼
 2. Feature Extraction (3,404 classical numbers per view)
    ├── Shape & Edges     : multi-scale grayscale HOG + mid-core HOG + opponent-color HOG (LAB a*, b*)
    ├── Digit & Core Cues : soft darkness projections, 4-orientation left-digit gradients, base stroke, CC
    ├── Blur-Safe Grids   : 12×12 luminance, 12×12 core, 8×8 colour grids, 4×8 polar rings, Gabor bank
    └── Texture & Colour  : full & core LPQ (blur-invariant phase), HSV/LAB moments, core colour fractions
    │
    ▼
 3. Normalization & Split-PCA (per view, fitted on training tracks only)
    ├── StandardScaler + Glyph-Boosted Group Weights (prevents outer-ring HOG from drowning digits)
    ├── SVM branch (656 dims): PCA(200) HOG (×1.20) + PCA(100) Grid+Polar (×0.85) + 356 Compact (×1.00) → L2-norm
    └── Tree branch (476 dims): PCA(80) HOG + PCA(40) Grid+Polar + 356 Compact (no L2-norm needed for trees)
    │
    ▼
 4. Hybrid Ensemble + 3-View Binary "20 vs 30" Specialist (all pure-NumPy at test time)
    ├── 3 View-Specialized RBF-SVMs (V_light, V_flat, V_gated) with 5-fold track-aware OOF Platt calibrators
    ├── 2 View-Specialized HistGradientBoosting Tree Ensembles (V_light, V_flat, class_weight={0: 2.0}, blend=0.12)
    └── 3-View Binary "20 vs 30" Specialist RBF-SVMs (V_light 0.25, V_flat 0.50, V_gated 0.25) on inner-glyph features (443 dims)
        (smoothly refines P(0) vs P(1) with alpha=0.90 when P(0) + P(1) > 0.70, leaving Classes 2–4 untouched)
    │
    ▼
 5. Smart Inference Fusion (in infer.py)
    ├── Hybrid + Specialist prediction across all 3 views
    ├── If chroma tight-crop finds a bordered/far sign: blend in 0.20·P(cropped 3 views)
    └── If top confidence < 0.88 (ambiguous/hard image): blend in 0.28·P(4 light ±2px TTA shifts)
    │
    ▼
 Predicted Class (0–4)
```

### Why each improvement works (without overfitting!)

1. **Noise-gated impulse cleaning, dark-lift & isotropic deblur (`preprocessing_v7.py`):**
   - If MAD noise `< 6.0` (clean sharp signs), impulse filtering is skipped so 1 px digit strokes stay razor-sharp; when noisy (`≥ 6.0`), isolated salt-and-pepper spikes are removed cleanly.
   - White balance is damped (`40%`) so Class 4's blue disc keeps its colour; `p2–p98` stretch + adaptive gamma dark-lift run **before** noise estimation so `deep_night` noise is properly denoised instead of sharpened.
   - `V_flat` uses two-scale log Retinex (`σ=5`, `σ=14`) to remove shadows and glare smoothly.
   - `V_gated` adds an **isotropic Gaussian Wiener deblur** fallback (`_gaussian_psf`) when sharpness is low and blur is non-directional (`lens_blur` / `defocus_blur`), complementing its directional motion-blur deblurrer.
2. **Blur-safe & colour-opponent features (`features_v7.py`):**
   - Adding **opponent-color HOG** (`LAB a*` red–green, `b*` blue–yellow), **low-frequency normalized grids** (`12×12` `L`, `8×8` `a*`/`b*`, `4×8` polar rings), **multi-scale Gabor filters**, **core LPQ**, **soft continuous glyph projections**, and **4-orientation left-glyph gradients** gives smooth, blur- and low-resolution-tolerant cues.
3. **Glyph-Boosted Group Weights + Split-PCA + Hybrid SVMs & Trees (`train_v7.py`):**
   - Group weights boost inner-glyph features (`hog_core`, `digit_stroke`, `dir_grad`, `core_color`, `lpq_core`) and cap outer-ring HOG. Unsupervised PCA compresses redundant HOG (`2,568 → 200`) and Grid+Polar (`480 → 100`) while keeping all 356 compact cues uncompressed.
   - Combining **3 view-specialized RBF-SVMs** with **2 class-weighted `HistGradientBoosting` tree ensembles (`class_weight={0: 2.0}`)** provides genuine model diversity: SVMs excel at smooth boundary geometry, while trees ignore corrupted features under partial occlusion or local glare.
4. **3-View Binary `"20 vs 30"` Inner-Digit Specialist (`train_v7.py`, `svm_export.py`):**
   - A 5-class PCA spends most of its capacity separating circles, triangles, trucks, and arrows. A dedicated **3-view ensemble** of binary RBF-SVMs (`V_light=0.25`, `V_flat=0.50`, `V_gated=0.25`) trained strictly on Class 0 vs. Class 1 using **only inner-glyph features** (`hog_core`, `hog_midcore`, `grid_core12`, `digit_stroke`, `dir_grad`, `soft_proj`, `gabor`, `lpq_core`, `glyph_left`, `core_color`) focuses 100% on `"2"` vs. `"3"`, refining `P(0)` vs. `P(1)` (`alpha=0.90`, `cal_cw={0: 1.55}`) without affecting Classes 2–4 or suffering from single-view blind spots.
   - Support vector matrices are quantized to `float16` inside `models/v7/model.npz` (upcast to `float64` at load time), cutting bundle size from `96.92 MB` to `62.61 MB` (`59.71 MiB`) with `100.00%` Sklearn equivalence.
5. **Gated 3-View Chroma Tight-Crop + Confidence-Gated TTA (`infer.py`):**
   - Pure test-time strategies (zero training parameters!). When HSV segmentation detects an outer margin/far sign, all 3 views run on the cropped sign (`0.20` weight). Only when confidence `< 0.88` does it average 4 deterministic `±2 px` shifts on `V_light`.

---

## 4. Training Data, Zero-Leakage Split & Stratified Augmentation

**Base dataset (`0/ … 4/`):** 6,960 images across 232 physical sign tracks (~30 consecutive frames per physical sign).

| Class | Raw Images | Tracks | Augmentation per Image (Training Only) | Total Samples |
|:---:|---:|---:|---|---:|
| 0 (Speed 20) | 210 | 7 | 3 clean jitter + 8 stratified (motion, defocus, low-res, occlusion) + 3 compound `random_degrade` | 3,150 |
| 1 (Speed 30) | 2,220 | 74 | 3 compound `random_degrade` (+ resolution simulation) | 8,880 |
| 2 (No trucks) | 2,010 | 67 | 3 compound `random_degrade` (+ resolution simulation) | 8,040 |
| 3 (Priority) | 1,320 | 44 | 3 compound `random_degrade` (+ resolution simulation) | 5,280 |
| 4 (Go straight) | 1,200 | 40 | 3 compound `random_degrade` (+ resolution simulation) | 4,800 |
| **Total** | **6,960** | **232** | — | **30,150** |

### Zero-Leakage Discipline
- **Track-aware split (`seed=42`):** 80% of physical tracks per class (`186` tracks, `24,300` samples) go to **Training**; 20% (`46` tracks, `5,850` samples) go to **Held-Out Test**. Zero tracks overlap.
- **No test-set tuning:** Every feature, PCA dimension, group weight, calibration weight (`{0: 1.40}`), tree weight (`0.12`), and 3-view binary specialist weight (`alpha=0.90`, `cal_cw={0: 1.55}`) was validated strictly via **5-fold `StratifiedGroupKFold` CV on the 186 training tracks only**.
- **Unbiased calibration:** Each SVM's `LogisticRegression` Platt calibrator is fitted on out-of-fold decision margins from those 5 training folds, never on training-fit margins.

### Retraining from Scratch
```bash
python src/v7/extract_features.py     # Builds features/features_v7_aug.npz (3 views × 30,150 samples)
python train.py                       # Fits 3 SVMs + 2 HistGBs + Bin01 Specialist + exports models/v7/model.npz
```

---

## 5. Before vs. After Performance Comparison

> **Important:** The model is trained **strictly on the 80% training tracks**. None of the held-out tracks or `test_data/` folders were ever used for training, scaling, PCA fitting, or parameter selection.

### 5.1 Training Cross-Validation & Held-Out Track Split (`train.py`)

| Evaluation Set | Baseline V7 Acc | Final Acc | Δ Acc | Baseline V7 Weighted F1 | Final Weighted F1 | Δ Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|
| **5-Fold Training CV — All** | 81.64% | **85.81%** | **+4.17%** | 81.19% | **85.69%** | **+4.50%** |
| **5-Fold Training CV — Clean** | 97.60% | **98.44%** | **+0.84%** | 97.57% | **98.46%** | **+0.89%** |
| **5-Fold Training CV — Degraded** | 74.14% | **82.04%** | **+7.90%** | 73.55% | **81.94%** | **+8.39%** |
| **20% Held-Out Tracks — All** | 83.66% | **88.58%** | **+4.92%** | 83.52% | **88.58%** | **+5.06%** |
| **20% Held-Out Tracks — Clean** | 97.75% | **98.26%** | **+0.51%** | 97.75% | **98.29%** | **+0.54%** |
| **20% Held-Out Tracks — Degraded** | 76.91% | **85.59%** | **+8.68%** | 76.67% | **85.57%** | **+8.90%** |

*(Macro F1 jumped **77.79% → 85.06%** (+7.27%) on 5-Fold Training CV and **81.17% → 88.45%** (+7.28%) on 20% Held-Out Tracks; Held-Out Class 0 F1 reached **82.24%**.)*

### 5.2 End-to-End `predict.py` on Test Benchmarks (`test_data/`)

| Test Dataset (`N`) | Baseline V7 Acc | Final Acc | Δ Acc | Baseline V7 Weighted F1 | Final Weighted F1 | Δ Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|
| `01_hard_unseen` (36) | 100.00% | **100.00%** | 0.00% | 100.00% | **100.00%** | 0.00% |
| `02_extreme_hard` (50) | 92.00% | **94.00%** | **+2.00%** | 91.28% | **93.86%** | **+2.58%** |
| `03_held_out_clean` (1,380) | 97.68% | **98.26%** | **+0.58%** | 97.68% | **98.29%** | **+0.61%** |
| `04_held_out_degraded` (2,880) | 78.99% | **86.11%** | **+7.12%** | 78.84% | **86.12%** | **+7.28%** |
| `05_gtsrb_4000_stress` (6,750) | 88.33% | **92.25%** | **+3.92%** | 88.07% | **92.23%** | **+4.16%** |
| `gtsrb_official_test_2250` (2,250) | 99.69% | **99.91%** | **+0.22%** | 99.69% | **99.91%** | **+0.22%** |
| **Pooled All Test Data (13,346)** | — | **92.87%** | — | — | **92.79%** | — |

**Pooled All Test Data (`N=13,346`) Per-Class Breakdown (92.87% Acc / 92.79% wF1 / 92.14% Macro F1):**

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `0` (Speed limit 20) | 90.75% | 74.28% | **81.69%** | 1,637 |
| `1` (Speed limit 30) | 85.53% | 92.70% | **88.97%** | 3,438 |
| `2` (No heavy trucks) | 94.49% | 96.09% | **95.29%** | 3,197 |
| `3` (Priority at intersection) | 97.41% | 97.00% | **97.20%** | 2,597 |
| `4` (Go straight) | 98.24% | 96.89% | **97.56%** | 2,477 |

**Held-Out Clean (`03_held_out_clean`, N=1,380) Confusion Matrix (98.26% Acc / 98.29% wF1):**
```text
        0    1    2    3    4
  0    30    0    0    0    0
  1     8  429   13    0    0
  2     0    2  388    0    0
  3     0    0    1  269    0
  4     0    0    0    0  240
```

---

## 6. Quick Reference for Discussion & 2-Hour Extension

- **Want to add or modify a preprocessing step?** Edit `view_light`, `view_flat`, `view_gated`, or `chroma_tight_crop` in [`src/v7/preprocessing_v7.py`](src/v7/preprocessing_v7.py).
- **Want to add a new classical feature?** Append it in `extract_features_v7` and register its name & length in `FEATURE_GROUPS` (plus `HOG_GROUP_NAMES` or `GRID_POLAR_GROUP_NAMES` if it should be PCA-compressed) inside [`src/v7/features_v7.py`](src/v7/features_v7.py).
- **Want to adjust classifier hyperparameters, PCA dims, tree blend, specialist blend, or group weights?** Edit the top constants (`PCA_HOG_DIM`, `PCA_GRID_DIM`, `SVM_C`, `SVM_CLASS_WEIGHTS`, `CAL_CLASS_WEIGHTS`, `HGB_BLEND`, `BIN01_ALPHA`, `BIN01_VIEW_WEIGHTS`, `BIN01_CAL_CW`, `GLYPH_WEIGHT_OVERRIDES`, `VIEW_WEIGHTS`) in [`src/v7/train_v7.py`](src/v7/train_v7.py) and re-run `python train.py`.
- **Want to adjust inference blending or TTA?** Edit `predict_proba` in [`src/v7/infer.py`](src/v7/infer.py).
- **Why pure NumPy `.npz` instead of `.joblib` at grading time?** [`src/v7/svm_export.py`](src/v7/svm_export.py) stores all SVM support vectors, PCA matrices, calibrators, `HistGradientBoosting` decision trees, and the Binary `"20 vs 30"` Specialist as plain NumPy arrays, eliminating pickle/scikit-learn version mismatches completely.
