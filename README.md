# Traffic Sign Recognition — Production Pipeline (V7)

## 1. Overview & Competition Compliance

> **Production Release: Pipeline Version 7**  
> **Multi-View Gated Architecture:** Triple complementary physical rendering ({light}, V_{flat}, V_{gated}$), 2,036-D audited feature representation with 2D STFT Local Phase Quantization (LPQ), Group-Wise Variance Scaling ( = 1/\sqrt{\dim_g}$), and Pickle-Free Pure NumPy bundle (models/v7/model.npz, 71.27 MB).  
> **Key Benchmark Highlights:**  
> - **Folder 1: Hard Unseen Test Images (36 images):** **100.00% Accuracy (36/36 correct)** | **100.00% Macro F1**.  
> - **Folder 2: Extreme Hard Test Images (50 images):** **92.00% Accuracy (46/50 correct)** | **91.44% Macro F1**.  
> - **Combined Unlisted Test Total (86 images):** **95.35% Accuracy (82/86 correct)** | **95.22% Macro F1**.  
> - **Project Held-Out Clean Tracks (0% Leakage):** **95.51% Accuracy** (1,318 / 1,380).  
> - **Project Held-Out Degraded Tracks (0% Leakage):** **77.05% Accuracy** (2,219 / 2,880).  
> - **Project Held-Out Combined Total (4,260 images):** **83.03% Accuracy** | **83.10% Weighted F1** (95% Clustered Bootstrap CI: [78.17%, 87.97%]).  
> - **GTSRB 4,000 Stress Suite (16 conditions):** **75.83% Overall Accuracy / 70.03% Macro-F1**.  
> - **Camera / Sensor 1,800 Suite (12 conditions):** **80.33% Accuracy / 74.90% Macro-F1** (1,446 / 1,800).  
> - **Latency Profile:** Running mean ~61.0 ms / image (16.4 FPS on CPU).  
> - **Autograder Contract:** Pure Python 3.13, CPU-only, deterministic, pickle-free NumPy .npz storage.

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
- 
equirements.txt: Minimal, pinned dependencies for Python 3.13 (CPU only: 
umpy, opencv-python-headless, scikit-learn, scikit-image, joblib).
- predict.py: Primary prediction entrypoint accepting --input-dir and --output-csv.
- models/v7/model.npz: Serialized production model bundle (Scaler + Group Weights + SVC SVs + Platt Calibrator, 71.27 MB, pickle-free).
- 	est_data/: Complete benchmark datasets grouped by evaluation category.
- predictions.csv: Autograder compliant CSV with header ile_name,class.

### How to Run Predictions
`ash
python predict.py --input-dir test_data/01_hard_unseen --output-csv predictions.csv
`
- **Input Rule:** Only processes files ending in .png (case-insensitive) as required by Section 5.5.
- **Directory Resolver:** Resolves directories safely **only if the given path does not exist** on disk.
- **Output Rule:** Produces a CSV with exact header ile_name,class and rows formatted as ilename.png,class_int.

---

## 3. Benchmark Test Suites (	est_data/)

The repository includes all evaluated test sets grouped cleanly inside 	est_data/:
1. 	est_data/01_hard_unseen/ (36 images) — Real challenging test signs with natural noise, blur, and lighting changes (**100% accuracy**).
2. 	est_data/02_extreme_hard/ (50 images) — Synthetic extreme stress images (night, severe motion blur, sensor noise, heavy glare) (**92% accuracy**).
3. 	est_data/03_held_out_clean/ (1,380 images) — Clean frames from 20% strictly held-out physical video tracks (**95.51% accuracy**).
4. 	est_data/04_held_out_degraded/ (2,880 images) — Degraded frames across 12 realistic camera/sensor condition tracks (**77.05% accuracy**).
5. 	est_data/05_gtsrb_4000_stress/ (4,000 images) — Comprehensive GTSRB stress suite across 16 extreme degradation conditions (**75.83% accuracy**).

---

## 4. Pipeline Architecture Summary (V7)

`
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
         Platt            Platt            Platt
      Probability      Probability      Probability
            │                │                │
            └────────────────┼────────────────┘
                             ▼
               Geometric Probability Pooling
                log P(c) = (1/3) sum log P(c)
                             ▼
                     Predicted Class ID
`

For full mathematical derivations, feature tables, ablation studies, and step-by-step reproduction instructions, refer to [docs/FULL_PROJECT_DOCUMENTATION.md](file:///d:/CMPG3/1st%20Term/4-%20Image/image%20project/docs/FULL_PROJECT_DOCUMENTATION.md).
