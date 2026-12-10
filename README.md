# Traffic Sign Recognition — Classical CV + Classical ML (Pipeline V10)

Given a cropped image of a German traffic sign, the system predicts one of 5 classes.
It uses **only classical image processing and classical machine learning** (OpenCV, scikit-learn,
NumPy, SciPy). There is no deep learning and no pretrained network.

| Class | Sign | What it looks like |
|:---:|---|---|
| 0 | Speed limit 20 | red ring, white inside, "20" |
| 1 | Speed limit 30 | red ring, white inside, "30" |
| 2 | No heavy trucks | red ring, white inside, truck silhouette |
| 3 | Priority at the next intersection | red-bordered triangle, black cross |
| 4 | Go straight | solid blue disc, white upward arrow |

**Technical report — every decision with its measured evidence, everything excluded and why, the
prediction and training pipelines, confusion matrices and per-class results, Q&A and the 2-hour-task
playbook: [docs/V10_DESIGN.md](docs/V10_DESIGN.md).**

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
- Writes `predictions.csv` with the header `file_name,class` and one row per `.png` (class 0–4);
  an unreadable image gets class 1 instead of crashing the run.
- Loads the trained model `models/v10/model.joblib` (18 MB, committed). It never trains, never
  downloads anything and gives byte-identical output on every run.
- About 9 ms per image on one CPU core (2,250 images in ~20 s).

Retrain: `python train.py` (~3 min, needs the training folders `0/`–`4/`) · options: `--cv`, `--speed 0,1,5`, `--geom-safe 5,6`, `--skip-features`.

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
        F1("<b>Sign features (2,224)</b><br/>HOG shape, colour rings,<br/>12x12 thumbnail, LPQ texture")
    end

    subgraph CLS["4. Classification"]
        direction TB
        S1{{"<b>Stage 1 SVM</b><br/>which of the 5 signs?"}}
        subgraph SPEC["Stage 2: digit specialist"]
            direction TB
            F2("<b>Digit features (5,524)</b><br/>central digit area: signed HOG,<br/>Haar-like contrasts, DoG HOG")
            S2{{"<b>Stage 2 SVM</b><br/>20 or 30?"}}
        end
    end

    subgraph OUTP["5. Output"]
        direction TB
        O1(["<b>Class 2, 3 or 4</b><br/>No trucks, Priority, Go straight"])
        O2(["<b>Class 1</b><br/>Speed 30"])
        O3(["<b>Class 0</b><br/>Speed 20"])
        OUT[("<b>predictions.csv</b><br/>file_name,class; one row per .png")]
    end

    IN --> LD --> MD --> CR --> IL --> F1 --> S1
    S1 -- "other sign" --> O1
    S1 -- "speed limit" --> F2 --> S2
    S2 -- "score above -0.5" --> O2
    S2 -- "score -0.5 or below" --> O3
    O1 & O2 & O3 --> OUT

    classDef io fill:#1f2937,stroke:#8b949e,stroke-width:1.5px,color:#e6edf3
    classDef step fill:#0d2240,stroke:#58a6ff,stroke-width:1.5px,color:#e6edf3
    classDef decide fill:#271a3f,stroke:#bc8cff,stroke-width:2px,color:#e6edf3
    classDef result fill:#0f2a1c,stroke:#3fb950,stroke-width:1.5px,color:#e6edf3
    class IN io
    class LD,MD,CR,IL,F1,F2 step
    class S1,S2 decide
    class O1,O2,O3,OUT result
    style INPUT fill:#161b22,stroke:#30363d,stroke-width:1px,color:#8b949e,stroke-dasharray:5 4
    style PRE fill:#161b22,stroke:#30363d,stroke-width:1px,color:#8b949e,stroke-dasharray:5 4
    style FEAT fill:#161b22,stroke:#30363d,stroke-width:1px,color:#8b949e,stroke-dasharray:5 4
    style CLS fill:#161b22,stroke:#30363d,stroke-width:1px,color:#8b949e,stroke-dasharray:5 4
    style SPEC fill:#1c1430,stroke:#6e40c9,stroke-width:1px,color:#d2a8ff
    style OUTP fill:#161b22,stroke:#30363d,stroke-width:1px,color:#8b949e,stroke-dasharray:5 4
    linkStyle default stroke:#8b949e,stroke-width:1.5px
```

Shapes: rounded box = processing step, hexagon = decision (SVM), pill = result, cylinder = output file.

| Box | Why it is there |
|---|---|
| Median filter | removes noise dots, but runs only when needed so clean digits stay sharp |
| Crop and resize | the sign fills the image and every image has the same size |
| Illumination fix | handles dark, foggy, shadowed and glared images without changing colour |
| Sign features | shape (HOG), colour, a blur-proof thumbnail and a blur-invariant texture (LPQ) |
| Stage 1 SVM | RBF-SVM on 5 classes (scaled, group-weighted, PCA 200) |
| Stage 2 SVM | 20 and 30 differ by one digit, so a second SVM looks only at the digits |
| Threshold -0.5 | Speed 30 is 12x more common than Speed 20, so unsure cases go to 30 |

### 2.2 Training pipeline (`train.py`)

```mermaid
%%{init: {"theme": "dark", "themeVariables": {"fontFamily": "Segoe UI, Helvetica, Arial, sans-serif", "lineColor": "#8b949e", "edgeLabelBackground": "#161b22"}}}%%
flowchart LR
    subgraph DATA["1. Data"]
        R[("<b>Training images</b><br/>folders 0-4: 6,960 images<br/>of 232 physical signs")]
    end

    subgraph AUG["2. Augmentation"]
        A("<b>Degraded copies</b><br/>2 per image<br/>(Speed 20: 20 copies)")
    end

    subgraph FEAT["3. Preprocessing + feature extraction"]
        direction TB
        P("<b>Preprocess + features</b><br/>exactly the same code<br/>as prediction")
        M[["<b>Feature matrix</b><br/>24,660 samples<br/>x 7,748 features"]]
    end

    subgraph TRAIN["4. Training"]
        direction TB
        T1{{"<b>Stage 1 SVM</b><br/>all 5 classes"}}
        T2{{"<b>Stage 2 SVM</b><br/>Speed 20 and 30 only"}}
    end

    subgraph SAVE["5. Model file"]
        J[("<b>models/v10/model.joblib</b><br/>both SVMs + threshold")]
    end

    R --> A --> P --> M
    R -- "clean image" --> P
    M --> T1 --> J
    M --> T2 --> J

    classDef io fill:#1f2937,stroke:#8b949e,stroke-width:1.5px,color:#e6edf3
    classDef step fill:#0d2240,stroke:#58a6ff,stroke-width:1.5px,color:#e6edf3
    classDef decide fill:#271a3f,stroke:#bc8cff,stroke-width:2px,color:#e6edf3
    classDef result fill:#0f2a1c,stroke:#3fb950,stroke-width:1.5px,color:#e6edf3
    class R io
    class A,P,M step
    class T1,T2 decide
    class J result
    style DATA fill:#161b22,stroke:#30363d,stroke-width:1px,color:#8b949e,stroke-dasharray:5 4
    style AUG fill:#161b22,stroke:#30363d,stroke-width:1px,color:#8b949e,stroke-dasharray:5 4
    style FEAT fill:#161b22,stroke:#30363d,stroke-width:1px,color:#8b949e,stroke-dasharray:5 4
    style TRAIN fill:#161b22,stroke:#30363d,stroke-width:1px,color:#8b949e,stroke-dasharray:5 4
    style SAVE fill:#161b22,stroke:#30363d,stroke-width:1px,color:#8b949e,stroke-dasharray:5 4
    linkStyle default stroke:#8b949e,stroke-width:1.5px
```

The degraded copies (blur, noise, dark light, glare, occlusion, rotation, zoom, JPEG, low
resolution) teach the model what damaged signs look like.

Every design decision was measured with this 5-fold cross-validation **grouped by physical sign**:
all frames and twins of a sign stay on one side, so the model is always tested on signs it has
never seen, both clean and with one unseen defect filter.

---

## 3. Results

Weighted F1 re-weighted to the hidden test's class mix (60 / 720 / 660 / 420 / 390):

| | V7 (Phase 0: 94.71) | V8 | V9 | **V10** |
|---|---|---|---|---|
| GTSRB official test (clean) | 99.69 | 99.96 | 99.96 | **99.96** |
| Sign-grouped CV, unseen signs + one defect | – | 88.09 | 91.51 | **92.17** |

Sign-grouped 5-fold CV of V10 (`python train.py --cv`): clean held-out images accuracy 98.53 %,
weighted F1 98.52 %; with one defect filter 92.20 % / 92.17 %. Per-class tables and confusion
matrices: [docs/V10_DESIGN.md](docs/V10_DESIGN.md) §10.

---

## 4. Repository layout

```
predict.py                 # entry point used for grading (inference only)
train.py                   # retrains the model and writes models/v10/model.joblib
requirements.txt           # pinned versions (Python 3.13, CPU only)
models/v10/model.joblib    # trained two-stage model: scalers + PCA + RBF-SVMs + threshold
docs/V10_DESIGN.md         # technical report (decisions, evidence, results)
predictions_sample.csv     # example of the output format
src/v10/
    robust_io.py           # .png listing, safe image reading (gray / RGBA / 16-bit PNGs), CSV writing
    preprocess.py          # gated median, 8 % crop, 48x48, LAB stretch + CLAHE
    features.py            # HOG, colour rings, thumbnail, LPQ + digit features (signed HOG, Haar, DoG)
    model.py               # Stage / TwoStageModel / Predictor, loads the model file
    augment.py             # synthetic defects used for the training twins
    build_dataset.py       # builds the training feature file (clean + degraded copies)
    train.py               # fits both SVMs; --cv for sign-grouped cross-validation
```
