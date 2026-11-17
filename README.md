# Traffic Sign Recognition — Production Pipeline (V7)

## 1. Overview & Competition Compliance

> **Production Release: Pipeline Version 7 (Enhanced OOF-Calibrated)**  
> **Multi-View Gated Architecture:** Triple complementary physical rendering ($V_{\text{light}}, V_{\text{flat}}, V_{\text{gated}}$), 2,036-D audited feature representation with 2D STFT Local Phase Quantization (LPQ), Group-Wise Variance Scaling ($w_g \propto 1/\sqrt{\dim_g}$), Multi-Threaded Track-Aware Out-Of-Fold (OOF) Platt Calibration, and Pickle-Free Pure NumPy bundle (`models/v7/model.npz`, 71.27 MB).  

### Key Benchmark Highlights (Evaluated on Full 11,096 Benchmark Corpus):
- **Overall Benchmark Corpus (11,096 images):** **87.39% Accuracy** | **87.19% Weighted F1** | **86.66% Macro F1**
- **Folder 1: Hard Unseen Test Images (36 images):** **100.00% Accuracy (36/36 correct)** | **100.00% Macro F1**
- **Folder 2: Extreme Hard Test Images (50 images):** **92.00% Accuracy (46/50 correct)** | **91.67% Weighted F1**
- **Folder 3: Project Held-Out Clean Tracks (1,380 images):** **98.19% Accuracy** | **98.19% Weighted F1** (0% Track Leakage)
- **Folder 4: Project Held-Out Degraded Tracks (2,880 images):** **79.62% Accuracy** | **79.40% Weighted F1** (0% Track Leakage)
- **Folder 5: GTSRB Stress Suite (6,750 images across 27 conditions):** **88.40% Accuracy** | **88.24% Weighted F1**
- **Inference Equivalence:** **100.0% match** between serialized pure NumPy bundle (`model.npz`) and scikit-learn training pipeline.
- **Latency Profile:** Running mean ~6.9–61.0 ms / image (16.4 to 145 FPS on CPU).
- **Autograder Contract:** Pure Python 3.13, CPU-only, deterministic, pickle-free NumPy `.npz` storage.

This repository contains an end-to-end image classification pipeline that recognizes traffic signs from raw images using **strictly classical computer vision and classical machine learning** (no deep learning or pretrained neural networks), adhering 100% to the course project specification.

### Supported Classes
- **Class 0:** Speed Limit 20 (Circular, red border, white interior, '20' glyph)
- **Class 1:** Speed Limit 30 (Circular, red border, white interior, '30' glyph)
- **Class 2:** No Heavy Trucks (Circular, red border, white interior, red silhouette truck)
- **Class 3:** Priority at Intersection (Red-bordered equilateral triangle pointing upward, white interior, black crossroad glyph)
- **Class 4:** Go Straight (Circular, solid blue background, white upward vertical arrow)

---

## 2. Autograder Submission Contract (Section 5)

The repository layout strictly implements the autograder submission contract:
- `requirements.txt`: Minimal, pinned dependencies for Python 3.13 (CPU only: `numpy`, `opencv-python-headless`, `scikit-learn`, `scikit-image`, `joblib`).
- `predict.py`: Primary prediction entrypoint accepting `--input-dir` and `--output-csv`. Automatically computes and logs evaluation metrics (Accuracy, Weighted F1, Macro F1, Per-class metrics) in the terminal if ground-truth labels are present in the image filenames.
- `train.py`: High-performance training pipeline with clean, percentage-based progress reporting, track-aware cross-validation, and multi-threaded out-of-fold calibration.
- `models/v7/model.npz`: Serialized production model bundle (Scaler + Group Weights + SVC SVs + Platt Calibrator, 71.27 MB, pickle-free pure NumPy).
- `test_data/`: Complete benchmark datasets grouped by evaluation category.
- `predictions.csv`: Autograder compliant CSV with header `file_name,class`.

### How to Run Predictions
```bash
python predict.py --input-dir test_data/01_hard_unseen --output-csv predictions.csv
```
- **Input Rule:** Only processes files ending in `.png` (case-insensitive) as required by Section 5.5.
- **Directory Resolver:** Resolves directories safely **only if the given path does not exist** on disk.
- **Output Rule:** Produces a CSV with exact header `file_name,class` and rows formatted as `filename.png,class_int`.
- **Automatic Metric Logging:** If filename has class markers (e.g. `_c0_` or `class0_`), prints Accuracy, Weighted F1, and per-class stats directly to the console.

### How to Evaluate All Test Suites
```bash
python evaluate_all.py
```
Runs predictions across all 5 benchmark suites and displays a unified comparison table with Weighted F1, Macro F1, and Accuracy.

### How to Train the Model from Scratch
```bash
python train.py
```
- Uses track-aware zero-leakage splitting.
- Features multi-threaded 5-fold out-of-fold calibration across CPU cores.
- Displays clean percentage progress without cryptic solver dumps.
- Exports both `models/v7/model.npz` (pure NumPy) and `models/production_model.joblib`.

---

## 3. Benchmark Evaluation Results (11,096 Images Total)

| Test Suite | Images | Accuracy | Weighted F1 | Macro F1 | Description / Condition |
| :---| :---: | :---: | :---: | :---: | :---|
| **01: Hard Unseen** | 36 | **100.00%** | **100.00%** | **100.00%** | Challenging real-world noise, blur, and lighting changes |
| **02: Extreme Hard** | 50 | **92.00%** | **91.67%** | **91.67%** | Deep night, severe motion blur, sensor noise, solar flare |
| **03: Held-Out Clean** | 1,380 | **98.19%** | **98.19%** | **97.50%** | Physical video tracks held out with 0% data leakage |
| **04: Held-Out Degraded** | 2,880 | **79.62%** | **79.40%** | **77.10%** | 12 camera/sensor degradation conditions on held-out tracks |
| **05: GTSRB Stress** | 6,750 | **88.40%** | **88.24%** | **88.24%** | 27 optical and environmental conditions (weather, yaw, blur) |
| **COMBINED TOTAL** | **11,096** | **87.39%** | **87.19%** | **86.66%** | Complete multi-suite grand evaluation corpus |

### Overall Per-Class Breakdown (Combined Benchmark):
- **Class 0 (Speed 20):** Precision = **97.4%** | Recall = **59.2%** | F1 = **73.7%** ($n = 1,577$)
- **Class 1 (Speed 30):** Precision = **74.1%** | Recall = **91.8%** | F1 = **82.0%** ($n = 2,718$)
- **Class 2 (No Trucks):** Precision = **88.2%** | Recall = **92.0%** | F1 = **90.1%** ($n = 2,537$)
- **Class 3 (Priority):** Precision = **95.0%** | Recall = **93.2%** | F1 = **94.1%** ($n = 2,177$)
- **Class 4 (Go Straight):** Precision = **95.8%** | Recall = **91.3%** | F1 = **93.5%** ($n = 2,087$)

---

## 4. Pipeline Architecture Summary (V7)

```
                       Raw BGR Image
                             │
            ┌────────────────┼────────────────┐
            ▼                ▼                ▼
         View 1           View 2           View 3
        V_light           V_flat           V_gated
      (Photometric      (Homomorphic      (Wiener Deblur
      Stabilization)     Filtering)       & Rectification)
            │                │                │
            ▼                ▼                ▼
        2,036-D          2,036-D          2,036-D
        Features         Features         Features
            │                │                │
            ▼                ▼                ▼
       Group-Scale      Group-Scale      Group-Scale
            │                │                │
            ▼                ▼                ▼
       OOF-Calibrated   OOF-Calibrated   OOF-Calibrated
        Platt Prob       Platt Prob       Platt Prob
            │                │                │
            └────────────────┼────────────────┘
                             ▼
               Geometric Probability Pooling
                log P(c) = (1/3) sum log P(c)
                             ▼
                     Predicted Class ID
```

For full mathematical derivations, feature group breakdown, and ablation studies, refer to [docs/FULL_PROJECT_DOCUMENTATION.md](file:///c:/Users/free%20bytes/Desktop/University/Image%20Processing/Project/Traffic Sign Recognition/docs/FULL_PROJECT_DOCUMENTATION.md) and [docs/PIPELINE_V7_ENHANCED_DOCUMENTATION.md](file:///c:/Users/free%20bytes/Desktop/University/Image%20Processing/Project/Traffic Sign Recognition/docs/PIPELINE_V7_ENHANCED_DOCUMENTATION.md).
