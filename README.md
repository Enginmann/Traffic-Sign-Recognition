# Traffic Sign Recognition — Classical CV + Classical ML Pipeline

Given a cropped image of a German traffic sign, this system predicts one of **5 classes**.
It uses **only classical image processing and classical machine learning** (OpenCV, scikit-image, scikit-learn, NumPy) — **zero deep learning and zero pretrained neural networks**.

| Class | Sign | What it looks like | Why it can be tricky |
|:---:|---|---|---|
| 0 | Speed limit 20 | Red ring, white inside, `"20"` | Rare in training (`7` tracks) and visually very close to `"30"` when blurry or small |
| 1 | Speed limit 30 | Red ring, white inside, `"30"` | Easily confused with `"20"` (`"2"` vs `"3"`) under blur, shadow, or noise |
| 2 | No heavy trucks | Red ring, white inside, red truck + black car | Same red ring as `0`/`1`, separated mainly by the red truck in the middle |
| 3 | Priority at next intersection | Red-bordered triangle, black cross | Distinct triangle outer shape + central cross |
| 4 | Go straight | Solid blue circle, white upward arrow | Distinct blue background + bright vertical white arrow |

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

- Reads **only** `.png` files in `--input-dir` (ignores hidden OS files or other formats).
- Writes `predictions.csv` with header `file_name,class` and one integer class (`0–4`) per `.png` file.
- Loads the pre-trained, pickle-free NumPy bundle from `models/v7/model.npz` (**59.48 MB / 56.73 MiB**, `float16`-compressed support vectors with **100.00%** scikit-learn equivalence). Never trains or uses the network at inference time, and produces **byte-for-byte identical** outputs across repeated runs.

---

## 2. Repository Layout

```text
predict.py                 # Grading entry point (inference only, strict CSV contract)
train.py                   # Retrains the hybrid + specialist ensemble & exports models/v7/model.npz
requirements.txt           # Exact pinned Python 3.13 CPU dependencies
models/v7/model.npz        # Pure-NumPy bundle: 3 RBF-SVMs + 3-View Binary 20/30 Specialist
pre/pipeline.py            # Core classical image restoration helpers
src/dataset.py             # Track-aware train/test split (prevents video-frame leakage)
src/v7/
    preprocessing_v7.py    # 3 complementary 48x48 views + gated chroma tight-crop
    v7_modules.py          # Noise estimator, line/isotropic Wiener deblur, ellipse rectify, LPQ
    features_v7.py         # 3,404-D classical feature extractor + Split-PCA index groups
    degradations.py        # Synthetic camera defects for training augmentation only
    extract_features.py    # Extracts 3-view clean + stratified degraded features from 0..4
    train_v7.py            # 5-run 80/20 CV, group scaling, Split-PCA, 3 RBF-SVMs, 3-View Bin01 Specialist
    eval_harness.py        # Weighted/Macro F1, track-clustered bootstrap CIs, reporting
    svm_export.py          # Exports & runs SVMs + HistGB trees + 3-View Bin01 Specialist in NumPy only
    infer.py               # Hybrid fusion + gated 3-view tight-crop + confidence-gated TTA
    robust_io.py           # Safe image loading (grayscale / RGBA / 16-bit / unicode) + CSV writer
```

---

## 3. Plain-English Glossary (Key Terms Used in This Project)

If you are reading this before a discussion or oral defense, here is what every technical phrase means in simple terms:

- **Physical Sign Track (Track-Aware Split):** Dataset images come from short video clips (~30 nearly identical frames per real street sign). A *track-aware split* keeps all frames of one physical sign in **either** training **or** testing, never both — preventing the model from "memorizing" near-duplicate frames.
- **MAD Noise Floor (`estimate_noise_sigma`):** A fast math check that measures random pixel grain/speckles across the image while ignoring real edges (like digits and borders), using the *Median Absolute Deviation* (MAD) of a high-pass filter.
- **Noise-Gated Filtering:** A safety switch ("gate") controlled by the MAD noise score. Clean, sharp images skip heavy smoothing so thin 1-pixel edges stay crisp; noisy images turn smoothing on so speckles don't look like fake edges.
- **White Balance (`Damped Gray-World`):** Fixes color tints (for example, yellow streetlights or blue shade). We *damp* it to `40%` strength so strong real sign colors (like the all-blue Class 4 sign) are not accidentally washed out to gray.
- **CLAHE (Contrast Limited Adaptive Histogram Equalization):** Locally boosts faint contrast inside small tiles (`6×6` grid) without blowing up noise, making dark or hazy digits easier to see.
- **Two-Scale Log-Retinex (`V_flat`):** Separates slow lighting changes (shadows, spotlights, glare) from the true painted surface using logarithms and two Gaussian blur scales (`σ=5` and `σ=14`), leaving a flat, shadow-free sign.
- **Wiener Deconvolution (`Deblurring`):** A frequency-domain (FFT) inverse filter that sharpens motion-blurred or out-of-focus images along an estimated blur kernel while keeping noise amplification under control (`K=0.03` or `0.05`).
- **Ellipse Rectification (`ellipse_rectify`):** Detects when a circular sign looks squashed into an oval (from viewing it at a sharp side angle) and warps it back toward a circle — *only* if the colored rim fits an ellipse reliably (`IoU ≥ 0.80`, `eccentricity ≥ 1.30`).
- **LAB Color Space (`L*, a*, b*`):** Splits color into lightness (`L*`), red-vs-green (`a*`), and yellow-vs-blue (`b*`), making red rings/trucks (`a*`) and blue discs (`b*`) much easier to measure separately from brightness.
- **HOG (Histogram of Oriented Gradients):** Counts edge directions (horizontal, vertical, diagonal) inside small spatial cells so the model captures shapes like `"2"`, `"3"`, triangles, and arrows.
- **LPQ (Local Phase Quantization):** A texture descriptor built from local frequency phases that stays stable even when an image is blurry.
- **Gabor Filters:** Directional wave filters (at multiple angles and scales) that strongly respond to curved vs. flat digit strokes (`"2"` vs `"3"`).
- **Split-PCA & Glyph-Boosted Group Weights:** Standardizing features so each group contributes fairly, boosting inner-digit groups, and using PCA (*Principal Component Analysis*) separately on HOG and Grid features so huge blocks don't drown out small color/digit features.
- **RBF-SVM (`SVC` with RBF Kernel):** A classical margin classifier that compares each test image's feature vector against thousands of stored reference examples (*support vectors*) to draw smooth nonlinear decision boundaries.
- **Out-of-Fold (OOF) Platt Calibration:** Fits a small `LogisticRegression` layer on cross-validation decision scores (never on training-fit scores) to turn raw SVM margins into well-behaved probabilities (`0.0` to `1.0`) that sum to `1` across the 5 classes.
- **HistGradientBoosting (`HistGB`):** An ensemble of classical decision trees where each new tree fixes mistakes left by earlier trees — strong against partial occlusions where an SVM's global vector distance gets disturbed.
- **Binary `"20 vs 30"` Specialist (`Bin01`):** A dedicated 3-view classifier that looks *only* at the inner circle and asks one question: **"Is this 20 or 30?"**
- **Gated Chroma Tight-Crop & Confidence-Gated TTA:** Two test-time helpers: cropping tight around colored borders if the sign is small in a wide frame, and testing 4 tiny `±2 px` shifts only when the main prediction is uncertain (`confidence < 88%`).
- **`float16` Quantization:** Saving the large SVM support-vector tables in 16-bit half precision instead of 32-bit floats, cutting file size nearly in half with negligible numerical difference.
- **Weighted F1 vs. Macro F1:** *Weighted F1* averages each class's F1 score weighted by how many images belong to that class (the main competition ranking metric); *Macro F1* averages all 5 classes equally, showing whether rare classes like Class `0` perform well too.

---

## 4. How the Pipeline Works (Step-by-Step Walkthrough)

Think of the pipeline as **three different camera "eyes"** cleaning every sign in complementary ways, turning each view into **3,404 classical numbers**, classifying with **3 view-specialized RBF-SVMs**, and calling in a **3-view `"20 vs 30"` specialist** whenever the top two speed limits are close:

```text
 Input PNG image
    │
    ▼
 1. Preprocessing (3 Complementary 48×48 Views)
    ├── V_light : noise-gated impulse clean → 40% white balance → p2–p98 stretch + dark-lift → MAD noise-gated CLAHE & bilateral filter
    ├── V_flat  : noise-gated impulse clean → 2-scale log-Retinex (σ=5, σ=14 removes shadows & glare) → CLAHE
    └── V_gated : chroma-ellipse rectify (96×96) → stretch + CLAHE → noise-gated denoise → motion OR isotropic Wiener deblur → 48×48
    │
    ▼
 2. Classical Feature Extraction (3,404 numbers per view)
    ├── HOG Edge Shapes (2,568 dims) : multi-scale gray HOG + core/mid-core HOG + LAB opponent-color HOG (a*, b*)
    ├── Blur-Safe Grids (480 dims)   : 12×12 gray, 12×12 core, 8×8 LAB a*/b*, and 4×8 polar rings
    └── Compact Cues (356 dims)      : soft digit projections, left-digit gradients, digit strokes, Gabor, LPQ (full & core), LAB/HSV color
    │
    ▼
 3. Group Weighting & Split-PCA (per view, fitted on 80% training tracks only)
    ├── StandardScaler + Glyph-Boosted Group Weights (prevents outer-ring HOG from drowning small inner digits)
    └── SVM Vector (656 dims) : PCA(200) HOG (×1.20) + PCA(100) Grid+Polar (×0.85) + 356 Compact (×1.00) → L2-normalized
    │
    ▼
 4. Multi-View RBF-SVM + 3-View Binary "20 vs 30" Specialist (all pure-NumPy at inference)
    ├── 3 View-Specialized RBF-SVMs (V_light 0.45, V_flat 0.30, V_gated 0.25) with 3-fold OOF Platt calibrators
    └── 3-View Binary "20 vs 30" Specialist (V_light 0.25, V_flat 0.50, V_gated 0.25) using 443 inner-glyph dims
        (smoothly refines P(0) vs P(1) with alpha=0.90 when P(0) + P(1) > 0.70; Classes 2–4 are untouched)
    │
    ▼
 5. Smart Test-Time Inference Fusion (infer.py)
    ├── Step A: Run Steps 1–4 on the original image across all 3 views → base probability vector P
    ├── Step B: If chroma tight-crop finds a bordered/far sign (16%–86% area), run Steps 1–4 on crop → 0.80·P + 0.20·P_crop
    └── Step C: If top class confidence < 0.88, average 4 deterministic ±2 px shifts on V_light → 0.72·P + 0.28·P_tta
    │
    ▼
 Predicted Class (0–4) written deterministically to predictions.csv
```

### What Happens in Each Step (and Why)

1. **Step 1 — Building 3 Complementary Views at `48×48` ([`src/v7/preprocessing_v7.py`](src/v7/preprocessing_v7.py)):**
   - **What it does:** Every input image (whatever its original size, aspect ratio, or bit depth) is resized cleanly into three `48×48` restorations designed for different defects:
     - **`V_light`** cleans isolated salt-and-pepper spikes *only* if MAD noise `≥ 6.0`, balances color tints softly (`40%`), stretches brightness (`p2–p98`) and lifts deep-night shadows (`adaptive gamma` when median lightness `< 100`) **before** measuring final noise, then chooses mild or strong CLAHE + bilateral smoothing + optional sharpening depending on how noisy the stretched image is.
     - **`V_flat`** focuses on harsh uneven shadows and bright glare spots by subtracting two blurred illumination estimates in log space (`σ=5` and `σ=14`) and applying `CLAHE`.
     - **`V_gated`** works at `96×96` first: it straightens perspective-squashed ovals (`ellipse_rectify`), picks denoising strength from MAD noise (`fastNlMeans` for extreme noise `> 22`, bilateral otherwise), and then runs either **directional motion Wiener deblurring** (if edges show one blurred streak direction and noise `< 16`) or **isotropic Gaussian Wiener deblurring** (if the image is unfocused with noise `< 12` and low Laplacian sharpness).
   - **Why:** No single filter handles dark night noise, diagonal shadows, motion blur, and crisp clean signs equally well. Having three views ensures at least one view always keeps clean digit structure.

2. **Step 2 — Extracting 3,404 Classical Features per View ([`src/v7/features_v7.py`](src/v7/features_v7.py)):**
   - **What it does:** Turns each `48×48` image into a structured 3,404-number vector covering four visual families:
     - **Shape & Edge HOGs (`2,568` dims):** Full-sign HOG (`8×8` and `12×12` cells), fine `24×24` center-core HOG (`4×4` cells), mid-core HOG, coarse `24×24`/`16×16` downscaled HOG (survives heavy blur), plus **opponent-color HOG** on LAB `a*` (red edges) and `b*` (blue/yellow edges).
     - **Blur-Safe Spatial & Polar Grids (`480` dims):** Downsampled normalized brightness (`12×12` full + `12×12` core), color grids (`8×8` `a*` and `b*`), and `4×8` polar ring averages — capturing coarse layout even when sharp edges vanish at `10×10` resolution.
     - **Digit & Inner-Core Structure (`115` dims):** Soft vertical/horizontal ink projections (`64` dims), 4-orientation left-half gradients (`16` dims, targeting where `"2"` and `"3"` differ most), base digit stroke descriptors (`8` dims), connected-component counts (`3` dims), and quadrant statistics (`24` dims).
     - **Blur-Invariant Texture, Geometry & Color (`241` dims):** Multi-scale Gabor responses (`24` dims), `64`-bin LPQ on the full sign + `64`-bin LPQ on the center core (`128` dims total), HSV/LAB moments and red/blue/black/white core fractions (`21` dims), plus outer border geometry, symmetry, and radial/annular profiles (`17` dims).
   - **Why:** HOG alone is vulnerable to heavy blur and ignores color; grids and LPQ survive blur; core red fractions immediately separate Class `2` (red truck) from `0`/`1`.

3. **Step 3 — Group Weighting & Split-PCA ([`src/v7/train_v7.py`](src/v7/train_v7.py)):**
   - **What it does:** Scales every feature by `StandardScaler` (fitted strictly on training tracks), multiplies each feature group by variance-balancing weights (`~1/√dim`) with extra weight (`GLYPH_WEIGHT_OVERRIDES`) on inner-digit and core-color cues, and then runs **PCA separately** on the large `HOG` block (`2,568 → 200`) and `Grid+Polar` block (`480 → 100`), while keeping all `356` compact features uncompressed. Each block is L2-normalized with block weights (`1.20 : 0.85 : 1.00`) and L2-normalized again (`656` dims total).
   - **Why:** Plain PCA over all 3,404 columns would spend almost every component on the `1,088`-dim outer-ring HOG and ignore the `15`-dim `core_color` or `16`-dim `dir_grad`. Splitting PCA preserves every specialized signal.

4. **Step 4 — Streamlined Multi-View RBF-SVM + 3-View Binary `"20 vs 30"` Specialist ([`src/v7/train_v7.py`](src/v7/train_v7.py), [`src/v7/svm_export.py`](src/v7/svm_export.py)):**
   - **What it does:** Combines two fast, pure-NumPy RBF-SVM layers (all slow `HistGradientBoosting` tree ensembles and `.joblib` exports were removed to cut per-run training time by ~2.7× and eliminate 2,000 pure-Python tree walks per test image):
     1. **Three 5-Class RBF-SVMs** (`C=16.0`, `class_weight={0: 2.0}`, one per view `V_light / V_flat / V_gated` with weights `[0.45, 0.30, 0.25]`), each converted to calibrated probabilities via a 3-fold out-of-fold `LogisticRegression` (`CAL_CLASS_WEIGHTS={0: 1.40}`).
     2. **A 3-View Binary `"20 vs 30"` Specialist (`Bin01`):** Three binary RBF-SVMs trained *strictly on Class `0` vs Class `1`* across `V_light (0.25)`, **`V_flat (0.50)`** (strongest on flattened shadows/glare), and `V_gated (0.25)` using only inner-digit features (`hog_core`, `hog_midcore` → `PCA 150`; `grid_core12` → `PCA 48`; `245` compact inner cues = `443` dims total, `cal_cw={0: 1.55}`). It smoothly re-splits `P(0)` and `P(1)` (`alpha=0.90`) only when `P(0) + P(1) > 0.70`, leaving `P(2), P(3), P(4)` completely unchanged.
   - **Why:** Removing `HistGB` actually *improved* held-out and pooled test accuracy while making training ~2.7× faster and inference faster. Storing SVM support vectors as `float16` keeps `models/v7/model.npz` at **`59.48 MB` (`56.73 MiB`)** with **`100.00%`** label agreement.

5. **Step 5 — Smart Test-Time Inference Fusion ([`src/v7/infer.py`](src/v7/infer.py)):**
   - **What it does:** After scoring the full image across all 3 views:
     - **Gated Chroma Tight-Crop:** Checks HSV red/blue rim contours; if the sign is a smaller region inside black borders or wide scenery (`16%–86%` of image area), re-runs all 3 views on that tight crop and blends it in (`0.20` weight).
     - **Confidence-Gated TTA:** If the top predicted class probability is still `< 0.88`, runs 4 deterministic `±2 px` shifts on `V_light` and blends them in (`0.28` weight) to rescue borderline off-center crops.
   - **Why:** Clean, centered signs (`≥ 88%` confidence) pay zero extra runtime and never get distorted, while awkward borders or slight crop shifts get an automatic second look.

---

## 5. Training Data, Zero-Leakage Split & Stratified Augmentation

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
- **5-Run Shuffled 80/20 Track-Aware CV (`StratifiedGroupKFold`, `n_splits=5, shuffle=True, random_state=42`):** Shuffles all `232` physical sign tracks and evaluates `5` completely disjoint `80%` train / `20%` unseen track splits (`0%` track overlap per run) so every single track is evaluated once as unseen test data.
- **Canonical Production Export (`seed=42`, `test_ratio=0.20`):** Trains the final exported `models/v7/model.npz` strictly on the `186` training tracks (`24,300` samples), leaving the `46` held-out tracks (`5,850` samples) and `test_data/` completely unseen.
- **No test-set tuning:** Every feature, PCA dimension, group weight, calibration weight (`{0: 1.40}`), and 3-view binary specialist weight (`alpha=0.90`, `cal_cw={0: 1.55}`) was validated strictly via training CV (`CAL_FOLDS=3` OOF Platt calibration).

### Retraining from Scratch
```bash
python src/v7/extract_features.py     # Builds features/features_v7_aug.npz (3 views × 30,150 samples)
python train.py                       # Runs 5x 80/20 CV + exports canonical models/v7/model.npz
```

---

## 6. Before vs. After Performance Comparison

> **Important:** The model is trained **strictly on 80% training tracks**. None of the held-out tracks or `test_data/` folders were ever used for training, scaling, PCA fitting, or parameter selection.

### 6.1 5-Run Shuffled 80/20 Cross-Validation (`train.py`)

Each run uses a distinct shuffled 80% train / 20% unseen validation track split across the `232` tracks (`0%` overlap):

| Run (Train / Val Tracks) | All Acc | Weighted F1 | Macro F1 | Clean Acc | Degraded Acc | Class 0 F1 |
|---|---:|---:|---:|---:|---:|---:|
| **Run 1/5** (`186` / `46` tracks) | 84.48% | 84.11% | 84.40% | 98.55% | 80.44% | 71.96% |
| **Run 2/5** (`185` / `47` tracks) | 86.77% | 86.90% | 85.77% | 98.09% | 83.27% | 75.41% |
| **Run 3/5** (`185` / `47` tracks) | 89.35% | 89.39% | 87.82% | 99.50% | 86.21% | 72.98% |
| **Run 4/5** (`186` / `46` tracks) | 84.60% | 84.55% | 84.99% | 98.19% | 80.69% | 77.54% |
| **Run 5/5** (`186` / `46` tracks) | 89.79% | 89.83% | 89.18% | 98.91% | 86.98% | 82.29% |
| **5-Run Mean ± Std** | **87.00 ± 2.26%** | **86.96 ± 2.37%** | **86.43 ± 1.80%** | **98.65 ± 0.52%** | **83.52 ± 2.71%** | **76.04 ± 3.68%** |
| **5-Run Pooled OOF (`N=30,150`)** | **86.95%** | **86.91%** | **86.41%** | — | — | — |

### 6.2 Canonical 80/20 Held-Out Track Split (`seed=42`, `N=5,850`)

| Evaluation Set | Baseline V7 Acc | Final Acc | Δ Acc | Baseline V7 Weighted F1 | Final Weighted F1 | Δ Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|
| **20% Held-Out Tracks — All** | 83.66% | **88.94%** | **+5.28%** | 83.52% | **88.94%** | **+5.42%** |
| **20% Held-Out Tracks — Clean** | 97.75% | **98.33%** | **+0.58%** | 97.75% | **98.36%** | **+0.61%** |
| **20% Held-Out Tracks — Degraded** | 76.91% | **86.04%** | **+9.13%** | 76.67% | **86.02%** | **+9.35%** |

*(Macro F1 on Held-Out Tracks jumped **81.17% → 88.75%** (+7.58%); Held-Out Class 0 F1 reached **82.73%**.)*

### 6.3 End-to-End `predict.py` on Test Benchmarks (`test_data/`)

| Test Dataset (`N`) | Baseline V7 Acc | Final Acc | Δ Acc | Baseline V7 Weighted F1 | Final Weighted F1 | Δ Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|
| `01_hard_unseen` (36) | 100.00% | **100.00%** | 0.00% | 100.00% | **100.00%** | 0.00% |
| `02_extreme_hard` (50) | 92.00% | **94.00%** | **+2.00%** | 91.28% | **93.86%** | **+2.58%** |
| `03_held_out_clean` (1,380) | 97.68% | **98.26%** | **+0.58%** | 97.68% | **98.29%** | **+0.61%** |
| `04_held_out_degraded` (2,880) | 78.99% | **86.25%** | **+7.26%** | 78.84% | **86.28%** | **+7.44%** |
| `05_gtsrb_4000_stress` (6,750) | 88.33% | **92.24%** | **+3.91%** | 88.07% | **92.22%** | **+4.15%** |
| `gtsrb_official_test_2250` (2,250) | 99.69% | **99.91%** | **+0.22%** | 99.69% | **99.91%** | **+0.22%** |
| **Pooled All Test Data (13,346)** | — | **92.89%** | — | — | **92.81%** | — |

**Pooled All Test Data (`N=13,346`) Per-Class Breakdown (92.89% Acc / 92.81% wF1 / 92.17% Macro F1):**

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `0` (Speed limit 20) | 90.06% | 74.71% | **81.67%** | 1,637 |
| `1` (Speed limit 30) | 85.80% | 92.58% | **89.06%** | 3,438 |
| `2` (No heavy trucks) | 94.44% | 96.09% | **95.26%** | 3,197 |
| `3` (Priority at intersection) | 97.56% | 96.88% | **97.22%** | 2,597 |
| `4` (Go straight) | 98.24% | 97.01% | **97.62%** | 2,477 |

**Held-Out Clean (`03_held_out_clean`, N=1,380) Confusion Matrix (98.26% Acc / 98.29% wF1):**
```text
        0    1    2    3    4
  0    30    0    0    0    0
  1     9  429   12    0    0
  2     0    2  388    0    0
  3     0    0    1  269    0
  4     0    0    0    0  240
```

---

## 7. Quick Reference for Discussion & 2-Hour Extension

- **Want to add or modify a preprocessing step?** Edit `view_light`, `view_flat`, `view_gated`, or `chroma_tight_crop` in [`src/v7/preprocessing_v7.py`](src/v7/preprocessing_v7.py).
- **Want to add a new classical feature?** Append it in `extract_features_v7` and register its name & length in `FEATURE_GROUPS` (plus `HOG_GROUP_NAMES` or `GRID_POLAR_GROUP_NAMES` if it should be PCA-compressed) inside [`src/v7/features_v7.py`](src/v7/features_v7.py).
- **Want to adjust classifier hyperparameters, PCA dims, calibration folds, specialist blend, or group weights?** Edit the top constants (`PCA_HOG_DIM`, `PCA_GRID_DIM`, `SVM_C`, `SVM_CLASS_WEIGHTS`, `CAL_CLASS_WEIGHTS`, `CAL_FOLDS`, `BIN01_ALPHA`, `BIN01_VIEW_WEIGHTS`, `BIN01_CAL_CW`, `GLYPH_WEIGHT_OVERRIDES`, `VIEW_WEIGHTS`) in [`src/v7/train_v7.py`](src/v7/train_v7.py) and re-run `python train.py`.
- **Want to adjust inference blending or TTA?** Edit `predict_proba` in [`src/v7/infer.py`](src/v7/infer.py).
- **Why pure NumPy `.npz` instead of `.joblib` at grading time?** [`src/v7/svm_export.py`](src/v7/svm_export.py) stores all SVM support vectors (`float16`), PCA matrices, calibrators, and the 3-View Binary `"20 vs 30"` Specialist as plain NumPy arrays, eliminating pickle/scikit-learn version mismatches completely.
