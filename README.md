# Traffic Sign Recognition — Classical CV + Classical ML (Pipeline V7)

Given a cropped image of a German traffic sign, the system predicts one of 5 classes.
It uses **only classical image processing and classical machine learning** (OpenCV, scikit-image,
scikit-learn, NumPy). There is no deep learning and no pretrained network.

| Class | Sign | What it looks like |
|:---:|---|---|
| 0 | Speed limit 20 | red ring, white inside, "20" |
| 1 | Speed limit 30 | red ring, white inside, "30" |
| 2 | No heavy trucks | red ring, white inside, truck silhouette |
| 3 | Priority at the next intersection | red-bordered triangle, black cross |
| 4 | Go straight | solid blue disc, white upward arrow |

---
## 0. Team 
| Name | Code |
| :--- | :--- |
| Emad Adham | 91240486 |
| Omar Ahmed | 91240494 |
| Omar Abdelaziz | 91240513 |
| Mohamed Amir | 91240638 |

---
## 1. Quick start

```bash
pip install -r requirements.txt          # Python 3.13, CPU only
python predict.py --input-dir <folder_with_png_images> --output-csv predictions.csv
```

- Reads every `.png` file in `--input-dir`.
- Writes `predictions.csv` with the header `file_name,class` and one row per image (class 0–4).
- Loads the trained model from `models/v7/model.npz`, which is included in the repo. It never trains,
  never downloads anything, and gives the same output on every run.
- Takes roughly 40–50 ms per image on a laptop CPU.

---

## 2. Repository layout

```
predict.py                 # entry point used for grading (inference only)
train.py                   # retrains the model and writes models/v7/model.npz
requirements.txt
models/v7/model.npz        # trained model: scaler + SVM + calibrator, pure NumPy (no pickle)
pre/pipeline.py            # restoration chain used by the V_light view
src/dataset.py             # track-aware train/test split
src/v7/
    preprocessing_v7.py    # the 3 preprocessing "views"
    v7_modules.py          # helper descriptors (LPQ, core colour, ...)
    features_v7.py         # 2,036-D feature vector
    degradations.py        # synthetic camera defects used for training augmentation
    extract_features.py    # builds the training feature file (clean + degraded copies)
    train_v7.py            # scaling, SVM, calibration, held-out evaluation, export
    eval_harness.py        # group scaling, bootstrap confidence intervals
    svm_export.py          # exports the SVM to .npz and runs it with NumPy only
    infer.py               # loads the .npz and predicts one image
    robust_io.py           # safe image reading (gray / RGBA / 16-bit PNGs)
```

---

## 3. The pipeline

```
 PNG image
    │
    ▼
 1. Preprocessing   → 3 cleaned 48×48 versions ("views") of the sign
    │
    ▼
 2. Features        → 2,036 numbers per view (shape, colour, digit strokes, texture)
    │
    ▼
 3. Scaling         → standardise + re-weight feature groups so no group dominates
    │
    ▼
 4. RBF-SVM         → 10 one-vs-one decisions between the 5 classes
    │
    ▼
 5. Calibration     → decisions turned into class probabilities; views blended if the image is blurry
    │
    ▼
 class 0–4
```

### 3.1 Preprocessing: three complementary views

Every image is first padded to a square (so it is never stretched) and resized to **48×48**.
Then three cleaned versions are made, each aimed at a different kind of real-world damage:

| View | Aimed at | Main steps |
|---|---|---|
| **V_light** (main view) | dark/bright images, colour casts, mild noise | gray-world white balance → LAB percentile contrast stretch → CLAHE on lightness → noise-gated bilateral filter → light unsharp mask |
| **V_flat** | shadows and glare across the sign | single-scale Retinex: divide by a heavily blurred illumination estimate, then CLAHE |
| **V_gated** | blur and heavy noise | colour-based ellipse rectification → noise level estimate → denoising whose strength depends on the noise level (Non-Local Means or bilateral) → Wiener deconvolution only when a blur kernel is detected confidently |

"Gated" means a step only runs when a measurement says it is needed, so a clean image is not
damaged by filters meant for a bad one.

### 3.2 Features (2,036 per view)

Each view is described by 14 groups of hand-crafted features:

| Group | Dims | What it captures |
|---|---:|---|
| HOG (macro + mid scale) | 1,088 | overall edge layout: circle vs triangle, inner symbol |
| HOG on the sign core | 600 | the inner glyph (digits, truck, cross, arrow) |
| Coarse HOG (24×24, 16×16) | 160 | rough shape that survives blur |
| Glyph gradients (left digit) | 51 | strokes of the first digit, the "2" vs "3" problem |
| Digit base stroke | 8 | flat bottom of a "2" vs round bottom of a "3" |
| LPQ texture | 64 | Local Phase Quantization, a texture code that blur barely changes |
| Core colour fractions | 15 | how much red / blue / white / black is in the centre |
| Colour moments | 6 | mean and spread of colour |
| Spatial quadrants | 24 | the same cues per quadrant, so a partly covered sign still matches |
| Annular rim | 6 | colour of the outer ring |
| Radial profile | 6 | brightness from centre to edge |
| Contour geometry | 4 | outer shape measurements |
| Connected components | 3 | number and size of dark blobs in the centre |
| Left–right symmetry | 1 | the arrow and triangle are symmetric, digits are not |

### 3.3 Scaling

The features are standardised (`StandardScaler`, fitted on training data only). Then each **group**
gets a weight. Without this, the ~1,850 HOG numbers would drown out the few dozen colour and digit
numbers. Weights are roughly 1/√(group size), with extra weight on the digit-stroke, core-HOG,
core-colour and LPQ groups, because those separate the classes that are hardest to tell apart
(20 vs 30).

### 3.4 Classifier: RBF-SVM

- A support vector machine with an RBF kernel (`C = 16`, `gamma = "scale"`), trained one-vs-one,
  so it makes 10 pairwise decisions.
- **Class imbalance:** class 0 has only 210 training images, against 2,220 for class 1. Class 0
  gets double weight in the SVM, plus more augmented copies (see §4).

### 3.5 Calibration and view blending

- The SVM's raw decision values become probabilities through a logistic-regression (Platt)
  calibrator.
- The calibrator is fitted on **out-of-fold** decisions from 5-fold cross-validation grouped by
  track. It therefore never sees decision values for images the SVM was trained on.
- At prediction time V_light is always used.
- A blur score is computed from the variance of the Laplacian divided by the image brightness. If
  the image looks blurry, the probabilities from V_flat and V_gated are averaged in, weighted by
  how blurry it is. This lets two views out-vote one view that was fooled.

### 3.6 Export

The scaler, group weights, support vectors and calibrator are saved as plain NumPy arrays in
`models/v7/model.npz`. `predict.py` re-implements the SVM decision function in NumPy, so no pickle
is loaded at grading time. After export, training checks that the NumPy predictions match
scikit-learn's.

---

## 4. Data and training

**Training data:** the provided folders `0/ … 4/`, 6,960 images in total. Each physical sign was
filmed as a **track** of 30 consecutive frames; the file name is `<gtsrb_id>_<track>_<frame>.png`.

| Class | Images | Tracks |
|:---:|---:|---:|
| 0 | 210 | 7 |
| 1 | 2,220 | 74 |
| 2 | 2,010 | 67 |
| 3 | 1,320 | 44 |
| 4 | 1,200 | 40 |

### Track-aware split (no leakage)

The 30 frames of one track are almost identical: same sign, same background, same light. If the
frames were shuffled one by one, near-copies of the test images would sit in the training set and
the test score would be falsely high.

So the split works on **whole tracks**:

- For each class, 20% of its tracks are held out as the test set: 46 tracks, 1,380 images.
- The other 80% are used for training.
- No track appears on both sides. The code asserts this.

The split uses a fixed seed (`--seed 42`), so **every training run uses the same split and gives the
same model**. Choosing a different seed draws a different set of held-out tracks, but always whole
tracks, never individual frames.

### Augmentation

`extract_features.py` adds synthetic camera defects to every training image:

- **Kinds of defect:** blur, noise, JPEG, low light, glare, shadow, fog, rain, colour cast,
  vignette, low resolution, perspective, occlusion and borders. Up to 3 are combined per copy.
- **Number of copies:** each image gets 2 degraded copies; class 0 gets 6 because it has so few
  images.
- **Seeds:** each image has its own fixed random seed, so the augmented set is identical on every
  run.

### Retraining

```bash
python src/v7/extract_features.py     # builds features/features_v7_aug.npz (clean + degraded)
python train.py                       # split, scale, SVM, calibration, evaluation, export
```

`train.py` prints the held-out test results and writes `models/v7/model.npz`.

---

## 5. Results on the held-out test split

These come from running `predict.py` on the clean images of the 46 held-out tracks (1,380 images).
The model never saw these tracks during training.

| Metric | Value |
|---|---:|
| Accuracy | 97.68% |
| **Weighted F1** | **97.68%** |
| Macro F1 | 97.82% |

| Class | n | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| 0 Speed 20 | 30 | 93.8% | 100.0% | 96.8% |
| 1 Speed 30 | 450 | 98.2% | 94.9% | 96.5% |
| 2 No trucks | 390 | 95.0% | 98.2% | 96.6% |
| 3 Priority | 270 | 99.6% | 99.6% | 99.6% |
| 4 Go straight | 240 | 99.6% | 99.6% | 99.6% |

Confusion matrix (rows = true class, columns = predicted class):

```
        0    1    2    3    4
  0    30    0    0    0    0
  1     2  427   20    1    0
  2     0    6  383    0    1
  3     0    1    0  269    0
  4     0    1    0    0  239
```

### Limitations

- **Class 0 is the weak point of the data.** It has only 7 physical signs, so only 1 track
  (30 images) could be held out for testing. Its 100% recall here is measured on a single sign.
- **The most common error is "30" predicted as "No trucks"** (20 images). Both are red rings with a
  white centre, and they differ only in the inner symbol.
- **Training and prediction differ slightly.** Training uses only V_light features, while
  prediction blends in the other two views for blurry images.
