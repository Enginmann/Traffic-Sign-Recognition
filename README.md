# Traffic Sign Recognition — Classical CV + Classical ML (Pipeline V10)

Given a cropped image of a German traffic sign, the system predicts one of 7 classes.
It uses **only classical image processing and classical machine learning** (OpenCV, scikit-learn,
NumPy, SciPy). There is no deep learning and no pretrained network.

| Class | Sign | What it looks like |
|:---:|---|---|
| 0 | Speed limit 20 | red ring, white inside, "20" |
| 1 | Speed limit 30 | red ring, white inside, "30" |
| 2 | No heavy trucks | red ring, white inside, truck silhouette |
| 3 | Priority at the next intersection | red-bordered triangle, upright arrow with a crossbar |
| 4 | Go straight | solid blue disc, white upward arrow |
| 5 | Stop (extension) | red octagon, "STOP" |
| 6 | Uneven road (extension) | red-bordered triangle, two low bumps |

**Technical report (7 classes): [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)** covers every
design decision and why, the defects, the extension, the confusion matrix and per-class results.
Detailed Phase 1 experiments (5 classes): [docs/V10_DESIGN.md](docs/V10_DESIGN.md).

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

- Reads every `.png` file in `--input-dir` (everything else is ignored).
- Writes `predictions.csv` with the header `file_name,class` and one row per `.png` (class 0–6);
  an unreadable image gets class 1 instead of crashing the run.
- Loads the trained model `models/v10/model.joblib` (37 MB, committed). It never trains and
  never downloads anything.

Retrain: `python train.py` (about 15 min, needs the training folders `0/`–`6/`) · options: `--cv`, `--speed 0,1,5`, `--geom-safe 5,6`, `--skip-features`.

---

## 2. The pipeline

### 2.1 Prediction pipeline (`predict.py`)

```mermaid
%%{init: {"theme": "dark", "themeVariables": {"fontFamily": "Segoe UI, Helvetica, Arial, sans-serif", "lineColor": "#8b949e", "edgeLabelBackground": "#161b22"}}}%%
flowchart TD
    subgraph INPUT["1. Input"]
        direction TB
        IN(["<b>Input image</b><br/>any .png: gray, RGB or RGBA, 8 or 16 bit"])
        LD("<b>Load</b><br/>convert to 8-bit colour; unreadable file gives class 1")
    end

    subgraph PRE["2. Preprocessing"]
        direction TB
        MD("<b>Median filter 3x3</b><br/>only when salt-and-pepper noise is detected")
        CR("<b>Crop and resize</b><br/>remove 8% border, scale to 48 x 48")
        IL("<b>Illumination fix</b><br/>contrast stretch + CLAHE on lightness only")
    end

    subgraph FEAT["3. Feature extraction"]
        direction TB
        F1("<b>Sign features (2,269)</b><br/>HOG shape, colour rings, 12x12 thumbnail,<br/>LPQ texture, blue-versus-red ratio")
    end

    subgraph CLS["4. Classification"]
        direction TB
        S1{{"<b>Main SVM</b><br/>which of the 7 signs?"}}
        subgraph SPEC["Digit specialist"]
            direction TB
            F2("<b>Digit features (5,524)</b><br/>central digit area: signed HOG,<br/>Haar-like contrasts, DoG HOG")
            S2{{"<b>20-vs-30 SVM</b><br/>20 or 30?"}}
        end
        subgraph TRI["Triangle specialist"]
            direction TB
            F3("<b>Symbol features (5,524)</b><br/>inside of the triangle:<br/>same three feature types")
            S3{{"<b>3-vs-6 SVM</b><br/>Priority or Uneven road?"}}
        end
    end

    subgraph OUTP["5. Output"]
        direction TB
        O1(["<b>Class 2, 4 or 5</b><br/>No trucks, Go straight, Stop"])
        O2(["<b>Class 1</b><br/>Speed 30"])
        O3(["<b>Class 0</b><br/>Speed 20"])
        O4(["<b>Class 3</b><br/>Priority"])
        O5(["<b>Class 6</b><br/>Uneven road"])
        OUT[("<b>predictions.csv</b><br/>file_name,class; one row per .png")]
    end

    IN --> LD --> MD --> CR --> IL --> F1 --> S1
    S1 -- "2, 4 or 5" --> O1
    S1 -- "0 or 1" --> F2 --> S2
    S1 -- "3 or 6" --> F3 --> S3
    S2 -- "score above -0.5" --> O2
    S2 -- "score -0.5 or below" --> O3
    S3 -- "score 0 or below" --> O4
    S3 -- "score above 0" --> O5
    O1 & O2 & O3 & O4 & O5 --> OUT

    classDef io fill:#1f2937,stroke:#8b949e,stroke-width:1.5px,color:#e6edf3
    classDef step fill:#0d2240,stroke:#58a6ff,stroke-width:1.5px,color:#e6edf3
    classDef decide fill:#271a3f,stroke:#bc8cff,stroke-width:2px,color:#e6edf3
    classDef result fill:#0f2a1c,stroke:#3fb950,stroke-width:1.5px,color:#e6edf3
    class IN io
    class LD,MD,CR,IL,F1,F2,F3 step
    class S1,S2,S3 decide
    class O1,O2,O3,O4,O5,OUT result
    style INPUT fill:#161b22,stroke:#30363d,stroke-width:1px,color:#8b949e,stroke-dasharray:5 4
    style PRE fill:#161b22,stroke:#30363d,stroke-width:1px,color:#8b949e,stroke-dasharray:5 4
    style FEAT fill:#161b22,stroke:#30363d,stroke-width:1px,color:#8b949e,stroke-dasharray:5 4
    style CLS fill:#161b22,stroke:#30363d,stroke-width:1px,color:#8b949e,stroke-dasharray:5 4
    style SPEC fill:#1c1430,stroke:#6e40c9,stroke-width:1px,color:#d2a8ff
    style TRI fill:#1c1430,stroke:#6e40c9,stroke-width:1px,color:#d2a8ff
    style OUTP fill:#161b22,stroke:#30363d,stroke-width:1px,color:#8b949e,stroke-dasharray:5 4
    linkStyle default stroke:#8b949e,stroke-width:1.5px
```

Shapes: rounded box = processing step, hexagon = decision (SVM), pill = result, cylinder = output file.

| Box | Why it is there |
|---|---|
| Median filter | removes noise dots, but runs only when needed so clean digits stay sharp |
| Crop and resize | the sign fills the image and every image has the same size |
| Illumination fix | handles dark, foggy, shadowed and glared images without changing colour |
| Sign features | shape (HOG), colour, a blur-proof thumbnail, a blur-invariant texture (LPQ) and a blue-versus-red ratio for dark "Go straight" signs |
| Main SVM | RBF-SVM on 7 classes (scaled, group-weighted, PCA 200) |
| 20-vs-30 SVM | 20 and 30 differ by one digit, so a second SVM looks only at the digits |
| 3-vs-6 SVM | both signs are the same red triangle, so a third SVM looks only at the symbol inside |
| Threshold -0.5 | Speed 30 is 12x more common than Speed 20, so unsure cases go to 30 |

#### The two specialist SVMs: 20 vs 30 and 3 vs 6

They are two separate SVMs with the same feature types and settings. Each looks at a different part
of the sign and is trained only on its own two classes.

| | 20-vs-30 SVM | 3-vs-6 SVM |
|---|---|---|
| Runs when the main SVM says | 0 or 1 | 3 or 6 |
| What is the same in both signs | red ring, white centre, the "0" | red triangle, white centre |
| What it must tell apart | the digit "2" or "3" | an upright arrow or two low bumps |
| Crop in the 48x48 image | `DIGIT_BOX`: rows 10-38, columns 10-38 (centre) | `TRI_BOX`: rows 14-44, columns 8-40 (lower and wider) |
| Features | signed HOG + Haar-like + DoG HOG | the same three, on its own crop |
| Training samples (with copies) | 19,710 | 14,790 |
| Decision | score above -0.5 gives 30, because 30 is far more common | score above 0 gives 6 |

### 2.2 Training pipeline (`train.py`)

```mermaid
%%{init: {"theme": "dark", "themeVariables": {"fontFamily": "Segoe UI, Helvetica, Arial, sans-serif", "lineColor": "#8b949e", "edgeLabelBackground": "#161b22"}}}%%
flowchart LR
    subgraph DATA["1. Data"]
        R[("<b>Training images</b><br/>folders 0-6: 8,130 images<br/>of 271 physical signs")]
    end

    subgraph AUG["2. Augmentation"]
        A("<b>Degraded copies</b><br/>K general + K shadow / rain / flare<br/>K = 2 (Stop 4, Uneven road 10, Speed 20: 20)")
    end

    subgraph FEAT["3. Preprocessing + feature extraction"]
        direction TB
        P("<b>Preprocess + features</b><br/>exactly the same code<br/>as prediction")
        M[["<b>Feature matrix</b><br/>57,570 samples<br/>x 13,317 features"]]
    end

    subgraph TRAIN["4. Training"]
        direction TB
        T1{{"<b>Main SVM</b><br/>all 7 classes"}}
        T2{{"<b>20-vs-30 SVM</b><br/>classes 0 and 1 only"}}
        T3{{"<b>3-vs-6 SVM</b><br/>classes 3 and 6 only"}}
    end

    subgraph SAVE["5. Model file"]
        J[("<b>models/v10/model.joblib</b><br/>three SVMs + threshold")]
    end

    R --> A --> P --> M
    R -- "clean image" --> P
    M --> T1 --> J
    M --> T2 --> J
    M --> T3 --> J

    classDef io fill:#1f2937,stroke:#8b949e,stroke-width:1.5px,color:#e6edf3
    classDef step fill:#0d2240,stroke:#58a6ff,stroke-width:1.5px,color:#e6edf3
    classDef decide fill:#271a3f,stroke:#bc8cff,stroke-width:2px,color:#e6edf3
    classDef result fill:#0f2a1c,stroke:#3fb950,stroke-width:1.5px,color:#e6edf3
    class R io
    class A,P,M step
    class T1,T2,T3 decide
    class J result
    style DATA fill:#161b22,stroke:#30363d,stroke-width:1px,color:#8b949e,stroke-dasharray:5 4
    style AUG fill:#161b22,stroke:#30363d,stroke-width:1px,color:#8b949e,stroke-dasharray:5 4
    style FEAT fill:#161b22,stroke:#30363d,stroke-width:1px,color:#8b949e,stroke-dasharray:5 4
    style TRAIN fill:#161b22,stroke:#30363d,stroke-width:1px,color:#8b949e,stroke-dasharray:5 4
    style SAVE fill:#161b22,stroke:#30363d,stroke-width:1px,color:#8b949e,stroke-dasharray:5 4
    linkStyle default stroke:#8b949e,stroke-width:1.5px
```

The degraded copies (blur, noise, dark light, glare, occlusion, rotation, zoom, JPEG, low
resolution, shadow polygons, rain, sun flare) teach the model what damaged signs look like.

Tests are **grouped by physical sign**: all frames and copies of a sign stay on one side, so the
model is always tested on signs it has never seen. Phase 1 decisions used 5-fold cross-validation;
the 7-class result below uses one 80/20 split.

---

## 3. Results

### 3.1 Current model (7 classes)

One 80/20 split by physical sign, 1,650 real test images from 55 unseen signs:
**accuracy 98.36 %, weighted F1 98.35 %**.

| Class | Correct | Precision | Recall | F1 |
|---|---|---|---|---|
| 0 Speed 20 | 26 / 30 | 100.00 | 86.67 | 92.86 |
| 1 Speed 30 | 447 / 450 | 97.81 | 99.33 | 98.57 |
| 2 No heavy trucks | 385 / 390 | 98.47 | 98.72 | 98.59 |
| 3 Priority | 269 / 270 | 99.26 | 99.63 | 99.45 |
| 4 Go straight | 226 / 240 | 100.00 | 94.17 | 97.00 |
| 5 Stop | 180 / 180 | 98.36 | 100.00 | 99.17 |
| 6 Uneven road | 90 / 90 | 93.75 | 100.00 | 96.77 |

The submitted model uses the same settings and is trained on all 8,130 images. Confusion matrix and
limitations: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md), sections 10 and 11.

### 3.2 Phase 1 (5 classes)

Weighted F1 re-weighted to the hidden test's class mix (60 / 720 / 660 / 420 / 390):

| | V7 (Phase 0: 94.71) | V8 | V9 | **V10** |
|---|---|---|---|---|
| GTSRB official test (clean) | 99.69 | 99.96 | 99.96 | **99.96** |
| Sign-grouped CV, unseen signs + one defect | – | 88.09 | 91.51 | **92.17** |

Sign-grouped 5-fold CV of the Phase 1 model: clean held-out images accuracy 98.53 %,
weighted F1 98.52 %; with one defect filter 92.20 % / 92.17 %. Per-class tables and confusion
matrices: [docs/V10_DESIGN.md](docs/V10_DESIGN.md) §10.

---

## 4. Repository layout

```
predict.py                 # entry point used for grading (inference only)
train.py                   # retrains the model and writes models/v10/model.joblib
requirements.txt           # pinned versions (Python 3.13, CPU only)
models/v10/model.joblib    # trained model: three RBF-SVMs with their scalers and PCA + threshold
docs/TECHNICAL_REPORT.md   # technical report for the 7-class version
docs/V10_DESIGN.md         # detailed Phase 1 experiments (5 classes)
predictions_sample.csv     # example of the output format
src/v10/
    robust_io.py           # .png listing, safe image reading (gray / RGBA / 16-bit PNGs), CSV writing
    preprocess.py          # gated median, 8 % crop, 48x48, LAB stretch + CLAHE
    features.py            # HOG, colour rings, thumbnail, LPQ, blue vs red + digit / triangle features (signed HOG, Haar, DoG)
    model.py               # Stage / TwoStageModel / Predictor, loads the model file
    augment.py             # synthetic defects used for the training twins
    ta_damage.py           # shadow, rain and sun-flare copies (extension)
    build_dataset.py       # builds the training feature file (clean + degraded copies)
    train.py               # fits the three SVMs; --cv for sign-grouped cross-validation
```
