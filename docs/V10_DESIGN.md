# Traffic Sign Recognition: V10 Pipeline Design (technical report)

> **What this document is for.** It is the technical report the brief asks for (§4). It explains
> every design decision with the number that justifies it, lists everything we tried and **excluded**
> with the reason, and describes the prediction and training pipelines exactly as the code runs them.
> After reading it, every team member should be able to (1) explain each step and *why* it is there,
> (2) answer "why not X?" with a measured number, and (3) change the pipeline quickly in the 2-hour task.
> Raw numbers: `results/v10/V10_STUDY.md` (V10 study), `results/v10/EXPERIMENTS.md` (V8 → V10 history).

**V10 in one line:** the V9 pipeline (gated median → 8 % crop → 48×48 → CIELAB stretch + CLAHE →
HOG / colour / thumbnail / LPQ → 5-class RBF-SVM) with a **stronger Speed-20/30 specialist** that reads
the digits with signed-gradient HOG + Haar-like features + Difference-of-Gaussians HOG.

**Contents**
1. The problem and what Phase 0 taught us
2. The main idea
3. Prediction pipeline (what the autograder runs)
4. Training pipeline (how the committed model is built)
5. How every decision was made (evaluation protocol, zero leakage)
6. Preprocessing: each step, why, evidence
7. Features: each group, why, evidence
8. Augmentation: two twins per image from a generic defect library
9. Classifier: two-stage RBF-SVM and the prior-aware threshold
10. Results: accuracy, confusion matrices, per-class performance
11. **What we excluded and why** (all versions, including the V10 study)
12. Version history V7 → V8 → V9 → V10
13. Lecture topics used and not used
14. Repository map, contract and commands
15. 2-hour task playbook
16. Likely discussion questions with short answers

---

## 1. The problem and what Phase 0 taught us

| Label | Sign | Look |
|---|---|---|
| 0 | Speed limit 20 | red ring, white disc, black "20" |
| 1 | Speed limit 30 | red ring, white disc, black "30" |
| 2 | No heavy trucks | red ring, white disc, black truck |
| 3 | Priority at next intersection | red-bordered white triangle, black cross |
| 4 | Go straight | solid blue disc, white arrow |

**Training data** (folders `0/`–`4/`): 6,960 images but only **232 physical signs**. Each sign was
filmed as a *track* of ~30 consecutive frames (`<class>_<track>_<frame>.png`) that are near-duplicates.
Speed 20 has only **7 physical signs** (210 images); Speed 30 has 74 (2,220 images).

**Metric:** weighted F1 on a hidden test set, ranked against the other teams (60 % of the grade).

**Phase 0.** V7 scored 99.69 % on the clean GTSRB official test images of these classes but only
**94.71 %** on Phase 0, so the hidden test is those images **with acquisition defects** (the brief:
uneven lighting, glare, occlusion, blur, "do not assume clean input"). **The competition is decided by
robustness to defects, not by clean accuracy.** The hidden class mix is 60 / 720 / 660 / 420 / 390
(GTSRB test proportions): Speed 30 is 12× more frequent than Speed 20.

---

## 2. The main idea

**Make the image canonical, describe it with a few strong, complementary cues, and let a specialist
decide the one hard pair.**
* Preprocessing removes what can be removed cheaply and safely (impulse noise when detected, the
  background border, size, lighting).
* Four feature groups describe the sign: **shape** (HOG), **colour layout** (hue histograms in rings),
  **coarse appearance** (12×12 thumbnail, survives blur) and a **blur-invariant texture** of the inner
  symbol (LPQ). A 5-class RBF-SVM decides.
* Speed 20 and 30 differ by one digit, so a **second SVM that sees only the digit area** decides between
  them, with a threshold that respects the real 1 : 12 frequency. In V10 this specialist reads the
  digit three complementary ways (signed gradients, block contrasts, band-pass gradients).
* Training uses the 6,960 real images + **two degraded twins per image** from a generic defect library,
  so every physical sign is also seen with defects.
* Every step stays only because removing it measurably lowers the score on **unseen physical signs**.

---

## 3. Prediction pipeline (what the autograder runs)

```
python predict.py --input-dir <folder> --output-csv predictions.csv

 every file ending in ".png" in the folder (sorted; everything else ignored)
   │  src/v10/robust_io.load_bgr_uint8: gray / RGBA / 16-bit -> 8-bit 3-channel BGR
   │  unreadable or corrupt file -> class 1 (most frequent class), never a crash
   ▼
 PREPROCESS  src/v10/preprocess.py
   1. impulse-noise detector: > 1 % impulse pixels -> median 3x3  (> 8 % -> twice)
   2. crop 8 % of each border (the GTSRB background margin)
   3. resize to 48 x 48   (INTER_AREA shrinking, INTER_CUBIC enlarging)
   4. CIELAB L channel only: 1-99 % percentile stretch, then CLAHE (clip 2.0, 4x4 tiles)
   ▼
 FEATURES  src/v10/features.py  extract() -> one vector of 7,748 numbers
   stage-1 groups: hog 1764 | color 60 | template 144 | lpq 256            (2,224 used)
   stage-2 groups: digit_signed 3528 | haar_digit 232 | digit_dog 1764    (5,524 used)
   ▼
 STAGE 1  src/v10/model.py  Stage: columns -> StandardScaler -> group weights -> PCA 200 -> RBF-SVM (5 classes)
   ├── predicts 2 / 3 / 4  ─────────────────────────────────────────────────────────► answer
   └── predicts 0 or 1 (a speed limit)
         STAGE 2   digit groups -> StandardScaler -> group weights -> PCA 150 -> RBF-SVM -> score d
                   d > -0.5 -> 1 (Speed 30)   else -> 0 (Speed 20)  ──────────────────► answer
   ▼
 predictions.csv   header "file_name,class", one row per .png, full file name, integer label
```

* Model file: `models/v10/model.joblib` (18.2 MB, committed). It is the only model file.
* **Speed:** 8.6 ms per image on one core (2,250 images in 19.4 s).
* **Deterministic:** no randomness at prediction, OpenCV single-threaded, pinned package versions;
  two runs give byte-identical CSVs (verified).
* **Contract tested end to end** (Phase-0-style dry run, `results/v10/PHASE0_DRYRUN_V10_transcript.txt`):
  fresh copy of the submission files, clean Python 3.13 venv + `pip install -r requirements.txt`,
  network blocked, run from another working directory, twice per folder. Official test, a junk folder
  (`.txt` / `.jpg` / `UPPER.PNG` / `Thumbs.db` / `.DS_Store` / a folder named `x.png` ignored; empty,
  truncated, gray, RGBA, 16-bit, 3×3 and 1200×900 `.png` classified, corrupt → class 1), an empty
  folder and a folder without `.png`: header `file_name,class`, one row per `.png`, labels 0–4,
  byte-identical runs, LF line endings, exit code 0, same predictions as the development environment.

---

## 4. Training pipeline (how the committed model is built)

`python train.py` (~3 minutes in total; the autograder never trains).

```
 6,960 real images in 0/ .. 4/   (any new integer folder, e.g. 5/, is picked up automatically)
   │
   │  src/v10/build_dataset.py   (multiprocessing, fixed seed per image -> reproducible)
   │    per real image: 1 clean sample + K_c degraded twins from src/v10/augment.py
   │    K_c = 2 x max(1, round(n_largest / n_c) - 1), capped at 40
   │        -> 2 twins for classes 1-4, 20 twins for Speed 20 (210 x 21 = 4,410 samples)
   │    every sample goes through the SAME preprocess() + extract() as predict.py
   │    + one held-out copy of each real image with one TA-suite filter (for CV only)
   ▼
 features/v10_train.npz   24,660 samples x 7,748 features   (~70 s)
   │
   │  src/v10/train.py   fit_model()
   │    stage 1: all 24,660 samples, groups hog+color+template+lpq, PCA 200, SVC(C=10)
   │    stage 2: the 11,070 Speed-20/30 samples only, groups digit_signed+haar_digit+digit_dog,
   │             PCA 150, SVC(C=10); threshold t = -0.5 stored in the model
   ▼
 models/v10/model.joblib   (fit ~75 s; 9,996 stage-1 support vectors)
```

Options: `--cv` (sign-grouped cross-validation report instead of fitting), `--repeats N`,
`--loto`, `--jobs`, `--speed 0,1,5` (more speed-limit classes in the specialist),
`--geom-safe 5,6` (classes that must never be mirrored), `--skip-features` (reuse the npz).

---

## 5. How every decision was made (evaluation protocol, zero leakage)

A choice is kept only if it **raises the score on images of physical signs the model has never seen**.

| Measurement | What it is | Why it matters |
|---|---|---|
| **CV filtered** (main) | 5-fold cross-validation **grouped by physical sign** (all frames and all twins of a sign on one side, asserted in every run); each held-out image scored after one unseen TA-suite filter | "a new physical sign with a defect" = the hidden-test situation, using training data only |

* **Why grouped by sign:** with a random split, the 29 sibling frames of a test image are in training
  and the score is inflated. Grouping measures new physical signs.
* **The V10 study protocol ("5 × 80/20"):** `StratifiedGroupKFold(5, shuffle)` over the 232 signs: 5
  runs, each trains on 80 % of the signs and tests on the other 20 %; the 5 test parts are disjoint, so
  every sign is tested exactly once and never trained on in that run.
* **Stability:** 10 different 5-fold partitions (50 runs) of the V9 model gave clean 98.32 ± 0.05,
  filtered 91.25 ± 0.19: the score barely depends on which signs land in the test part.
* **`test_data/` is never trained on.** It only confirms choices made with CV.

---

## 6. Preprocessing: "undo what can be undone, normalise what cannot"

File `src/v10/preprocess.py`. Evidence = change in weighted F1 (points) when the step is removed.

| # | Step | Lecture | Why | Evidence (remove →) |
|---|---|---|---|---|
| 1 | Any PNG → 3-channel `uint8` BGR | L02 | the grader may give gray / RGBA / 16-bit PNGs; BGR `uint8` is OpenCV's native format; colour is kept | contract test passes |
| 2 | **Gated median 3×3** (if > 1 % impulse pixels; twice if > 8 %) | L03 non-linear smoothing | the median is the textbook filter for salt & pepper; **gated** because on a clean image it thins the 2–3 px digit strokes | CV −0.22, 05 −0.39; s&p 15 %: 84.3 → 91.3 % |
| 3 | **Crop 8 % borders** | L02 geometry | GTSRB crops keep ~10 % background; cropping gives the digits ~20 % more pixels and removes background edges from HOG | adding it: CV +1.20, 05 +0.12, suite +0.45; 5 / 8 / 12 % ≈ equal → 8 % is the safe middle |
| 4 | **Resize 48×48** (AREA shrink, CUBIC enlarge) | L02 | one canonical size; GTSRB median ≈ 44 px; 6-px HOG cells tile 48 exactly; AREA prevents aliasing | required |
| 5 | **CIELAB L: 1–99 % stretch + CLAHE (2.0, 4×4)** | L02 contrast stretching, histogram equalisation | stretch fixes global dark / fog; CLAHE fixes local shadow / glare; only L is changed, so hue (a class cue) is untouched | without: CV −0.55, suite −0.75; without CLAHE: glare 87.7 → 83.7 % |

Order matters: the median runs first at full resolution (impulses are single pixels; after resizing
they smear into blobs), illumination runs last on the 48×48 image so CLAHE tiles always cover the
same part of the sign.

---

## 7. Features: each group, why, evidence

File `src/v10/features.py`. All groups are computed from the same preprocessed 48×48 image.

### 7.1 Stage 1 (5 classes): 2,224 numbers

| Group | Dims | Exactly how | Why / robust to | Evidence (remove →) |
|---|---|---|---|---|
| `hog` | 1,764 | HOG on 48×48 gray: 6-px cells, 2×2-cell blocks, stride 6 → 7×7 blocks × 4 × 9 unsigned bins, L2-Hys | signs are defined by **shape** (circle / triangle, digits / truck / arrow); block normalisation → lighting-invariant | CV −0.67, CV clean −0.85 |
| `color` | 60 | 3 rings (centre / rim / outside): 12-bin hue histogram, votes weighted by saturation × value, + 8 colour statistics | "red ring + white centre" vs "blue disc" vs "red triangle tips"; survives blur, noise, low resolution | **CV −3.94, 05 −2.11, suite −2.11** (strongest cue) |
| `template` | 144 | 12×12 gray thumbnail, mean 0 / std 1 | the sign "seen from far away": survives heavy blur, JPEG, tiny images | CV −0.61, suite −0.42 |
| `lpq` | 256 | Local Phase Quantization of the central 28×28: phase signs of the 7×7 local Fourier transform at 4 low frequencies → 8-bit code, 256-bin histogram | **blur-invariant by construction**: a symmetric blur does not change the low-frequency phase; blur was the weakest defect family | adding it: CV +0.57, suite +0.28, official +0.18 |

**Group weights:** after standardisation each dimension has variance 1, so a group's share of the RBF
distance would follow its dimension count (1,764 HOG vs 60 colour). Each group is multiplied by
√(w/d) so its share is exactly w: shape 0.40 : colour 0.14 : template 0.14 : LPQ 0.14.

### 7.2 Stage 2 (Speed 20 vs 30): 5,524 numbers — the V10 change

All on the **digit area**: rows / cols 10–38 of the 48×48 image (central 28×28), up-sampled to 32×32.
No colour and no outline, so the specialist **cannot** take a shortcut through the 7 Speed-20 signs'
particular lighting or background; it can only learn the digit.

| Group | Dims | Exactly how | Why it helps "2" vs "3" | Weight |
|---|---|---|---|---|
| `digit_signed` | 3,528 | HOG with **signed** gradients (0–360°, 18 bins), 4-px cells (`cv2.HOGDescriptor(..., signedGradient=True)`) | the digits are always dark on a light disc, so the gradient **direction** (dark→light vs light→dark) tells the left flank of a stroke from the right one. The open left side of "2" and the closed bowls of "3" differ more than with unsigned bins (the GTSRB benchmark's "HOG 2" uses signed bins for the same reason) | 1.0 (50 %) |
| `haar_digit` | 232 | **Haar-like features** (Viola–Jones) from an integral image: in every 8-px and 16-px window (stride half a window) 2-rect left−right, 2-rect top−bottom, 3-rect centre−sides, 4-rect diagonal; each divided by window area × image std (floor 4), clipped to ±8 | block-level light / dark contrasts ("is the upper-left darker than the lower-left?"). They are sums of pixels, not edges, so they survive blur and noise that flatten HOG; the std normalisation makes them contrast-invariant | 0.5 (25 %) |
| `digit_dog` | 1,764 | unsigned 4-px HOG of the **Difference of Gaussians** image (σ 0.8 − σ 2.4), re-normalised to 0–255 | DoG is a band-pass filter (Marr–Hildreth): it removes smooth lighting gradients and pixel noise and keeps structures of stroke width, so the HOG sees the strokes, not the shading | 0.5 (25 %) |

**Why three views and not one bigger HOG:** each view fails differently (signed HOG: very noisy
gradients; Haar: fine stroke shape; DoG: low-contrast strokes). Measured alone and in pairs, each
helps, and the three together are the best (§11.3). The V9 specialist (`hog_digit`, unsigned) is no
longer used by V10 and was removed from the code.

---

## 8. Augmentation: two twins per image from a generic defect library

File `src/v10/augment.py`. A classifier is only robust to defects it has seen, but copies cost time and
model size, and many copies of the same 7 Speed-20 signs add little new information.

| Training set | Augmented copies | CV filtered | 05 | Suite |
|---|---|---|---|---|
| real images only | 0 | 80.72 | 90.43 | – |
| V8: top every class up to 4,000 | 13,040 | 88.09 | 95.63 | – |
| 1 realistic twin per image | 8,850 | 90.05 | 96.30 | 95.70 |
| 1 generic twin per image | 8,850 | 90.21 | 96.37 | 95.64 |
| **2 generic twins per image (V9 / V10)** | **17,700** | **90.94** | **96.96** | **96.42** |

* Without augmentation the model loses ~5–10 points on defects: augmentation is necessary.
* What matters is that **every physical sign** is seen with defects, not the number of copies.
* **The generic library** = (a) camera defects (lighting, glare, occlusion, blur, noise, low
  resolution, JPEG, weather) with more weight on the measured weak families, and (b) the edits a TA
  can make with the lecture tools (box / median filter, sharpening, histogram equalisation, log /
  power law, negative, rotation ≤ 45° or zoom-out with a border, aspect change).
* One twin = 1–3 operations from different families in camera order (geometry → occlusion → weather
  → light → colour → blur → resolution → noise); family probabilities: geometry .26, blur .24,
  light .18, noise .16, occlusion .14, resolution .10, colour .08, weather .03; 10 % of twins are only
  a small rotation / shift.
* **Label safety:** every operation keeps the sign readable for a human. Horizontal mirroring is safe
  for these 5 classes (none is the mirror of another; `--geom-safe` protects a future left/right pair).

---

## 9. Classifier: two-stage RBF-SVM and the prior-aware threshold

File `src/v10/model.py` (`Stage`, `TwoStageModel`, `Predictor`), training in `src/v10/train.py`.

**One stage** = column selection → StandardScaler (fitted on training data only) → group weights →
PCA (200 for stage 1, 150 for stage 2; unsupervised, removes the redundancy of neighbouring HOG cells,
makes the SVM 5–10× faster; PCA 100 cost −0.35 CV) → `SVC(kernel='rbf', C=10, gamma='scale',
class_weight='balanced')`. C = 3 / 10 / 30 give CV 90.09 / 90.04 / 90.01: not critical.

**Why an RBF-SVM** (same features, official / 05 / suite): RBF-SVM 97.48 / 93.09 / 93.04, logistic
regression 97.26 / 91.29 / 90.38, linear SVM 97.31 / 90.70 / 89.88, kNN-5 96.36 / 86.23 / 84.74,
random forest 96.33 / 86.07 / 83.70. Linear models are close on clean images but lose ~3 points on
defects; the kernel bends the boundary around defective images.

**Why two stages:** Speed 20 has only 7 physical signs; a single 5-class SVM separates 20 from 30 by
those signs' lighting / tint / background, a shortcut that fails on new signs. Single stage: CV 85.57 /
official 97.54; two stages: CV 88.09 / official 99.96 (same data).

**Prior-aware threshold t = −0.5.** Stage 2 is trained on roughly balanced data (4,410 Speed-20 vs
6,660 Speed-30 samples) but the real test has 12× more Speed 30. Bayes decision theory: with unequal
priors the boundary moves toward the rare class, so when the digit is unreadable the best guess is
"30". Re-measured for V10 (5 × 80/20 by sign, and test_data):

| t | CV clean | CV filtered | Speed-20 recall (filt.) | 05 | Suite | Official |
|---|---|---|---|---|---|---|
| 0 | 98.28 | 91.20 | 81 % | 96.87 | 96.60 | 99.91 |
| −0.25 | 98.52 | 91.86 | 75 % | 97.08 | 97.00 | 99.96 |
| **−0.5** | **98.53** | **92.18** | 66 % | **97.19** | **97.06** | **99.96** |
| −0.75 | 98.31 | 92.05 | 57 % | 97.12 | 96.94 | 99.96 |
| −1 | 98.07 | 91.60 | 44 % | 96.88 | 96.79 | 99.87 |

−0.5 is the optimum on every measurement, as it was for V9.

---

## 10. Results: accuracy, confusion matrices, per-class performance

All numbers from the committed code path (`python tools/evaluate_v10.py`,
`python train.py --cv`). "Hidden-mix wF1" re-weights each class to the hidden test's
60 / 720 / 660 / 420 / 390 mix.

### 10.1 Summary

| Set | n | Accuracy | Weighted F1 | Hidden-mix wF1 | V9 (hidden-mix) |
|---|---|---|---|---|---|
| GTSRB official test, clean | 2,250 | 99.96 | 99.96 | **99.96** | 99.96 |
| 05 stress (27 camera defects) | 6,750 | 93.61 | 93.60 | **97.19** | 96.89 |
| TA filter suite (42 core filters) | 12,600 | 93.01 | 93.00 | **97.06** | 96.70 |
| 01 hard unseen | 36 | 97.22 | 97.20 | 99.61 | 99.61 |
| 02 extreme hard | 50 | 84.00 | 82.46 | 95.95 | 95.49 |
| 03 held-out clean (model without its 46 signs) | 1,380 | 98.48 | 98.48 | 98.42 | 98.35 |
| 04 held-out degraded (model without its 46 signs) | 2,880 | 80.07 | 80.13 | 81.20 | 80.68 |
| CV, unseen signs, clean (5-fold by sign) | 6,960 | 98.53 | 98.52 | – | 98.38 |
| CV, unseen signs + one filter | 6,960 | 92.20 | 92.17 | – | 91.51 |

### 10.2 Confusion matrices (rows = true class 0–4, columns = predicted)

```
official test (1 error in 2,250)     05 stress (6,750)                    CV clean, unseen signs (6,960)
 60   0   0   0   0                  1053  269   21    1    6            178   32    0    0    0
  0 719   1   0   0                     7 1321   21    1    0              1 2196   20    2    1
  0   0 660   0   0                     0    6 1335    8    1              0   18 1990    2    0
  0   0   0 420   0                     0   16    9 1325    0              0    7    2 1311    0
  0   0   0   0 390                     1   24   37    3 1285              1    3    9    4 1183
```

V9 on 05 had 977 correct Speed-20 images (345 read as 30) and 13 Speed-30 images read as 20; V10 has
1,053 (269 read as 30) and 7: the new specialist improves **both** directions.

### 10.3 Per-class precision / recall / F1 (%)

| Class | Official P / R / F1 | 05 stress P / R / F1 | CV clean P / R / F1 | CV filtered recall |
|---|---|---|---|---|
| 0 Speed 20 | 100 / 100 / 100 | 99.2 / 78.0 / 87.3 | 98.9 / 84.8 / 91.3 | 65.7 |
| 1 Speed 30 | 100 / 99.9 / 99.9 | 80.7 / 97.9 / 88.5 | 97.3 / 98.9 / 98.1 | 93.4 |
| 2 No trucks | 99.8 / 100 / 99.9 | 93.8 / 98.9 / 96.3 | 98.5 / 99.0 / 98.7 | 92.7 |
| 3 Priority | 100 / 100 / 100 | 99.0 / 98.1 / 98.6 | 99.4 / 99.3 / 99.4 | 91.7 |
| 4 Go straight | 100 / 100 / 100 | 99.5 / 95.2 / 97.3 | 99.9 / 98.6 / 99.2 | 94.3 |

(05 has 1,350 images per class, so Speed-30 *precision* there is pulled down by Speed-20 images; on the
real mix Speed 20 is 12× rarer and these errors weigh far less, which is what hidden-mix wF1 shows.)

### 10.4 Remaining weaknesses (honest list)

* **Speed 20 read as Speed 30 when the digit is destroyed** (05: 269 / 1,350). This is the intended
  prior bias: on the real mix "30" is right 12 times out of 13.
* **V10's specialist is more position-sensitive than V9's.** Per suite filter (300 images each) it
  gains on noise / blur (median 5×5 88.7 → 96.0, Gaussian noise σ35 88.0 → 95.0, mean blur 91.3 →
  97.3, dark + noise 75.0 → 82.3) but loses on geometry (shift 15 % 90.7 → 82.3, perspective tilt
  97.7 → 90.0, 45° rotation with black corners 61.0 → 56.7, half shadow 94.0 → 90.0): the 4-px cells
  and Haar windows are tied to where the digits sit in the fixed central crop. Overall the suite, 05,
  CV and 04 all improve, so V10 is kept (§11.3).
* Suite filters below 85 %: 45° rotation with black corners, centre occlusion 74 %, 25 % occlusion 79 %,
  rotation + low-res 78 %, shift 82 %, dark + noise 82 %.
* Filters that change the sign for a human too (vertical flip 61 %, 90° rotation 59 %) are deliberately
  not trained (§15.3 shows the one-line change if they are announced).

---

## 11. What we excluded and why

Every row was measured with the protocol of §5 unless noted. "CV" = sign-grouped CV filtered.

### 11.1 Preprocessing (V8 / V9 studies)

| Idea | Result | Decision |
|---|---|---|
| NL-means denoising (V8) | its gate measured noise after resizing (broken); fixed gate: still no gain (CV −0.05, official −0.18) | removed: noisy twins + HOG block normalisation already handle noise |
| Gray-world white balance | 05 −0.43, official −0.09 | rejected: colour is a class cue; "correcting" it destroys information |
| No preprocessing (resize only) | CV −0.99, suite −0.84, official −0.14 | the chain earns its place |
| Sharpening / Wiener deconvolution (V7) | amplifies noise, ringing halos distort HOG, slow | not used |
| Global histogram equalisation | one mapping can't fix a half shadow | CLAHE (local, clipped) instead |
| Always-on mean / Gaussian smoothing | blurs 2–3 px digit strokes | only the gated median |
| Sign segmentation + re-crop (colour threshold → morphology → largest component) | official −1.7, suite −3.1: the mask breaks under shadow / glare / grayscale | rejected; the fixed 8 % crop never fails badly |
| Padding removal (flood-fill constant borders, crop, inpaint) | zoom-out black 93 → 99 % but extreme gamma −3.7, JPEG −3; overall CV +0.03, 05 −0.10 | rejected: augmentation already covers padded images |

### 11.2 Features and classifiers (V8 / V9 studies)

| Idea | Result | Decision |
|---|---|---|
| Coarse HOG on 24×24 (V8) | remove: CV −0.06, 05 +0.09, suite −0.21 | dropped (no effect) |
| LBP texture (V8) | remove: CV +0.31, 05 −0.29, suite +0.66 | dropped (no consistent effect; also removed scikit-image) |
| LPQ of the whole sign / both halves | +0.14 / +0.24 CV vs +0.57 for the digit area alone | digit area only |
| LPQ in the stage-2 specialist | CV +0.06 / −0.14, official −0.09 | stage 1 only |
| 64-dim spatial colour layout | +0.0 added, −0.6 CV replacing `color` | not adopted |
| HOG with 8-px cells | CV −0.15, 05 −0.25 | 6-px cells kept |
| SIFT / ORB / Harris keypoints | few, unstable keypoints on 48-px blurred signs; variable count needs a codebook | dense HOG instead |
| GLCM texture | slower, weaker invariances than LBP, which itself gave nothing | not used |
| Hu moments / contour shape | need a clean segmentation, which fails under occlusion and shadow | not used |
| Logistic regression / linear SVM / kNN / random forest | 3–9 points worse than the RBF-SVM on defects (§9) | RBF-SVM |
| Single 5-class SVM | CV −2.5, official −2.4 vs two stages | two stages |
| More colour weight (0.25) | CV −0.13, 05 +0.04 | equal small-group weights |
| Thresholds 0 / −1 | worse than −0.5 (§9, both V9 and V10) | −0.5 |
| CNNs / pretrained networks | forbidden by the brief (§5.8) | – |

### 11.3 The V10 study: candidates from the suggestion list

Suggestions considered: a test-time committee of crops, a DoG contrast variant of the digit HOG,
signed gradients, Haar-like features, and a diverse classical ensemble (gradient-boosted trees). All
measured with 5 × 80/20 by sign (each sign tested once, zero leakage), then on every test_data folder.

| Candidate (weighted F1 %) | CV clean | CV filtered | Speed-20 recall (filt.) | Decision |
|---|---|---|---|---|
| V9 baseline (`hog_digit`) | 98.40 | 91.51 | 63 % | baseline |
| **Test-time committee**: average SVM scores over 5 / 8 / 11 % crops (all images or only uncertain ones) | 98.47 | 91.58 | 63 % | **excluded**: +0.07 only; 05 −0.06, suite +0.19; 3× the feature time. The 8 % crop is already the best single crop |
| **HistGradientBoosting blend** (0.2 / 0.4 of its probabilities with the SVM's) on the stage-1 PCA features | 98.38 / 98.33 | 91.49 / 91.16 | 63 % | **excluded**: trees on 200 PCA components are weaker than the RBF-SVM on the same input and add no independent view |
| **Haar-like features in stage 1** (816 dims, windows 8–24 px, whole sign) | 98.30 | 91.35 | 63 % | **excluded** (−0.16): HOG + colour + thumbnail already describe the outline; block contrasts add noise there |
| Stage 2: signed HOG only | 98.51 | 92.08 | 66 % | good, beaten by the combination |
| Stage 2: `hog_digit` + DoG HOG | 98.53 | 91.66 | 64 % | DoG alone with unsigned HOG: small gain |
| Stage 2: `hog_digit` + Haar | 98.48 | 92.04 | 66 % | Haar helps the digit |
| Stage 2: signed + Haar | 98.47 | 91.99 | 63 % | – |
| Stage 2: `hog_digit` + signed | 98.52 | 92.00 | 66 % | keeps geometric filters better, but 01 94.4 %, 02 82 %, 04 80.83 (worse) |
| Stage 2: signed + Haar, with the committee | 98.49 | 91.85 | 63 % | committee hurts here too |
| Stage 2: average of the V9 and V10 specialists' scores | – | – | – | suite 97.06, 05 97.16: no better than V10 alone |
| **Stage 2: signed + Haar + DoG (V10)** | **98.53** | **92.18** | **66 %** | **adopted** |

test_data, hidden-mix weighted F1 (official / 05 / suite / 01 / 02 / 03 / 04):

| | official | 05 | suite | 01 | 02 | 03 | 04 |
|---|---|---|---|---|---|---|---|
| V9 | 99.96 | 96.89 | 96.70 | 99.61 | 95.49 | 98.35 | 80.68 |
| V9 + committee | 99.96 | 96.83 | 96.89 | 99.61 | 95.49 | 98.28 | 80.69 |
| signed HOG | 99.96 | 97.09 | 97.08 | 99.61 | 95.49 | 98.42 | 80.95 |
| signed + Haar | 99.96 | 97.13 | 96.96 | 100.00 | 95.95 | 98.42 | 81.14 |
| `hog_digit` + signed | 99.96 | 97.15 | 97.09 | 99.18 | 95.49 | 98.42 | 80.83 |
| **V10** | **99.96** | **97.19** | **97.06** | 99.61 | **95.95** | **98.42** | **81.20** |

V10 is the best or equal-best on the CV and on 5 of the 7 folders and never worse than V9, at
+0.8 ms per image.

---

## 12. Version history V7 → V8 → V9 → V10

| | V7 (Phase 0: 94.71) | V8 | V9 | **V10** |
|---|---|---|---|---|
| Preprocessing | 3 "views", ~12 steps | median gate, resize, NL-means, stretch + CLAHE | median gate, **crop 8 %**, resize, stretch + CLAHE | same as V9 |
| Stage-1 features | 14 groups, 2,036 × 3 views | 5 groups, 2,500 | 4 groups (hog, color, template, LPQ), 2,224 | same as V9 |
| Stage-2 features | – (single stage) | digit HOG 1,764 | digit HOG 1,764 | **signed HOG + Haar + DoG HOG, 5,524** |
| Classifier | RBF-SVM + calibration | two-stage RBF-SVM | two-stage RBF-SVM, t = −0.5 | same |
| Augmentation | degraded copies | top-up to 4,000 / class | 2 generic twins / image | same |
| 05 (hidden-mix) | 94.35 | 95.50 | 96.89 | **97.19** |
| CV filtered | – | 88.09 | 91.51 | **92.18** |
| Suite | 92.69 | 96.12 | 96.70 | **97.06** |
| Official | 99.69 | 99.96 | 99.96 | 99.96 |

---

## 13. Lecture topics used and not used

| Lecture | Used? | Where / why, or why not |
|---|---|---|
| L02 Basic concepts | ✅ | colour spaces (BGR, HSV for colour features, CIELAB for illumination), crop, resize (AREA / CUBIC), robust image loading |
| L02 Intensity transformations | ✅ | percentile stretch + CLAHE; gamma, power law, log, negative, histogram equalisation as training defects |
| L03 Smoothing | ✅ | gated median; **Gaussian smoothing inside DoG** (V10); blur types as defects. Not used: always-on smoothing (thins digits), NL-means (no gain) |
| L04 Edge detection | ✅ | HOG gradients; **DoG = band-pass / Marr–Hildreth edge operator** (V10). Not used: Canny / Sobel maps as features (binary, threshold-sensitive) |
| L05 HOG | ✅ core | `hog` (6-px cells), **signed digit HOG** (V10), DoG digit HOG (V10) |
| Integral image / Haar-like features (Viola–Jones) | ✅ V10 | `haar_digit` in the specialist; rejected in stage 1 (measured) |
| L05 Linear classifiers | ✅ compared | ~3 points worse on defects; the RBF-SVM is their kernel extension |
| L06–07 SIFT / Harris | ❌ | few, unstable keypoints on 48-px blurred signs |
| L08–09 Deep learning | ❌ | forbidden |
| L10 Texture | ✅ LPQ / ⚠️ LBP dropped | LPQ of the digit area (+0.57 CV); LBP no consistent gain |
| Segmentation / morphology | ⚠️ tested, rejected | colour-mask localisation hurt (−1.7 official) |
| Ensembles | ⚠️ tested, rejected | crop committee and SVM + boosted-trees blend measured (§11.3) |

---

## 14. Repository map, contract and commands

**What the autograder uses:** `requirements.txt`, `predict.py` → `src/v10/{robust_io, preprocess,
features, model}.py` + `models/v10/model.joblib`. Nothing else.

| Path | Role |
|---|---|
| `predict.py` | entry point: exactly `--input-dir` and `--output-csv`; only `.png`; header `file_name,class`; never crashes |
| `train.py` | builds features + fits the model → `models/v10/model.joblib` |
| `requirements.txt` | numpy 2.1.3, scipy 1.14.1, opencv-python-headless 4.14.0.94, scikit-learn 1.9.1, joblib 1.6.0 (Python 3.13; the same versions the model was trained with) |
| `src/v10/robust_io.py` | PNG listing, robust loading, CSV writing, single-threaded OpenCV |
| `src/v10/preprocess.py` | §6 |
| `src/v10/features.py` | §7: `FEATURE_GROUPS`, `MAIN_GROUPS`, `SPEC_GROUPS`, `GROUP_WEIGHTS` |
| `src/v10/model.py` | `Stage`, `TwoStageModel`, `Predictor`, `load_model`, `MODEL_PATH` |
| `src/v10/augment.py`, `build_dataset.py` | §8, training matrix (`features/v10_train.npz`, not committed) |
| `src/v10/train.py` | §9: `MAIN_PCA / C`, `SPEC_PCA / C`, `SPEC_T`; `--cv` |
| `tools/evaluate_v10.py` | *(local only, not pushed)* official / 05 / 01 / 02 + filter suite (hidden-mix wF1); `--model <file>` |
| `tools/ta_filter_suite.py` | *(local only)* the deterministic evaluation filters |
| `results/v10/` | *(local only)* `V10_STUDY.md`, `EXPERIMENTS.md`, eval / CV logs, Phase-0 dry-run transcript |
| `test_data/`, `0/`–`4/` | *(local only)* evaluation sets (never trained on) and training images |

```
python predict.py --input-dir <dir> --output-csv predictions.csv   # what the grader runs
python train.py                                                    # rebuild the model (~3 min)
python train.py --cv --skip-features --jobs 5                      # sign-grouped CV report
python tools/evaluate_v10.py                                       # full robustness report
```

---

<!-- ## 15. 2-hour task playbook

### 15.1 Where to change what
| I want to… | Change |
|---|---|
| add / remove a preprocessing step | `preprocess()` in `src/v10/preprocess.py` (train and test both use it) |
| add a feature group | a function + one entry in `FEATURE_GROUPS`, `MAIN_GROUPS` or `SPEC_GROUPS`, `GROUP_WEIGHTS`, and one line in `extract()` |
| make the model robust to a new defect | add the operation to a family in `FAMILIES` (`augment.py`) or raise its `FAMILY_P` |
| change SVM settings / threshold | constants at the top of `src/v10/train.py` |

After any change: `python train.py`, then `python tools/evaluate_v10.py --quick`.

### 15.2 A new class
Put its images in a new integer folder (`5/`); it gets K twins automatically.

| The new class is… | Example | Run |
|---|---|---|
| visually distinct | stop, no entry | `python train.py` |
| another speed limit | Speed 50 | `python train.py --speed 0,1,5` → the digit specialist (signed HOG + Haar + DoG) becomes 3-class (argmax) |
| the mirror image of another class | turn left / right | `python train.py --geom-safe 5,6` |

### 15.3 A new / announced filter
1. Add it to `FILTERS` in `tools/ta_filter_suite.py`, run `python tools/evaluate_v10.py`.
2. A known fixed transform → undo it in `preprocess()` (e.g. rotate back, `255 - img`).
3. Otherwise add the operation to `augment.py` and retrain (~3 min).
4. If it is a geometric shift of the digits (V10's weaker side, §10.4), more shift / perspective
   twins for classes 0 / 1 are the direct fix.

---

## 16. Likely discussion questions with short answers

**Walk us through the pipeline.** §3, top to bottom, one sentence per box.

**What changed in V10 and why?** Only the Speed-20/30 specialist. Speed 20 was the weakest class
(filtered recall 63 %) and it is decided by stage 2 alone. Signed HOG + Haar + DoG: CV filtered
91.51 → 92.18, 05 96.89 → 97.19, suite 96.70 → 97.06, Speed-20 recall 63 → 66 %, official unchanged.

**Why signed gradients only in stage 2?** In stage 1, a sign must be recognised whether its symbol is
dark-on-light or light-on-dark (blue "go straight" has a white arrow; a negated image flips all
gradients), so unsigned bins are the right invariance. Inside the speed-limit disc the digits are
always dark on light, so the sign of the gradient is information, not nuisance.

**What is a Haar-like feature?** The difference between the pixel sums of adjacent rectangles,
computed in O(1) per rectangle from an integral image (Viola–Jones). We divide by area × image std
so brightness and contrast cancel.

**What does DoG do?** Gaussian(σ 0.8) − Gaussian(σ 2.4) is a band-pass filter: it removes slow
lighting gradients (low frequencies) and pixel noise (high frequencies) and keeps stroke-sized
structure; HOG on it sees the strokes, not the shading.

**Why not Haar everywhere?** Measured: in stage 1 it lowered CV filtered by 0.16; HOG and colour
already describe the outline. It helps only for the fine digit contrasts.

**Did you try an ensemble?** Yes: a test-time committee of 3 crops and an SVM + boosted-trees blend.
Neither helped (+0.07 and −0.02 / −0.35 CV filtered); the committee also triples the run time (§11.3).

**Does V10 have a downside?** Yes, measured: it is weaker on shifted / tilted digits (suite shift
90.7 → 82.3 %) while much stronger on noise and blur; the totals improve on every aggregate set.

**Why crop 8 %?** +1.2 points on unseen-sign CV with defects; 5 / 12 % score the same.

**Why gate the median?** It fixes salt & pepper (84 → 91 %) but thins digit strokes on clean images.

**Why CLAHE on CIELAB L?** Local, clipped equalisation fixes shadows / glare without touching hue.

**Why LPQ?** Blur was the weakest family; LPQ's codes are unchanged by symmetric blur: +0.57 CV.

**Why two stages and the −0.5 threshold?** Shortcut learning on 7 Speed-20 signs (single stage:
official 97.54 vs 99.96); −0.5 is the Bayes shift for the 12 : 1 prior and the measured optimum
for both V9 and V10.

**How do you know you didn't overfit the test data?** No test image is trained on; every choice is
made on CV grouped by physical sign, then confirmed on independent sets; 03 / 04 (made from
training signs) are only scored by models fitted without those signs.

**Is it deterministic and how fast?** No randomness at prediction, single thread, pinned versions:
identical CSVs; 8.6 ms per image. -->

---

### References
* J. Stallkamp et al., *Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition*, Neural Networks 32, 2012 (GTSRB; HOG with signed gradients).
* D. Marr, E. Hildreth, *Theory of Edge Detection*, Proc. R. Soc. B 207, 1980 (Difference of Gaussians).
* V. Ojansivu, J. Heikkilä, *Blur Insensitive Texture Classification Using Local Phase Quantization*, ICISP 2008 (LPQ).
* J. Greenhalgh, M. Mirmehdi, *Real-Time Detection and Recognition of Road Traffic Signs*, IEEE T-ITS 13(4), 2012 (HOG + SVM cascade).
