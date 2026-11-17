# Traffic Sign Recognition — Project Explanation

A plain-English, straightforward guide on how this system works from start to finish. No useless math, no academic formulas.

---

## 1. The Goal

You feed the system a cropped picture of a German traffic sign, and it tells you which of these 5 signs it is:

- **Class 0:** Speed Limit 20 (Red circle with "20")
- **Class 1:** Speed Limit 30 (Red circle with "30")
- **Class 2:** No Heavy Trucks (Red circle with a red truck silhouette)
- **Class 3:** Priority Road (Red triangle with a black cross)
- **Class 4:** Go Straight (Solid blue circle with a white upward arrow)

**Rule:** Classical computer vision and machine learning only. No deep learning, no neural networks, runs fast on normal CPU.

---

## 2. The 5 Steps from Image to Prediction

```
[Raw Photo] 
    │
    ▼
[Step 1: Clean the Image]      ──► Fix lighting, remove shadows, sharpen blur
    │
    ▼
[Step 2: Measure the Sign]     ──► Turn visual shapes, colors & digits into measurements
    │
    ▼
[Step 3: Balance Measurements] ──► Stop edge details from drowning out color & digits
    │
    ▼
[Step 4: The Decision Maker]   ──► Non-linear SVM compares classes head-to-head
    │
    ▼
[Step 5: Safety Check & Vote]  ──► Turn confidence into a solid percentage vote
    │
    ▼
[Final Predicted Class (0–4)]
```

---

### Step 1: Clean the Image (Multi-View Preprocessing)
Real camera shots from cars are messy — night time, harsh shadows under bridges, raindrops, or heavy motion blur.
Instead of hoping one filter fixes everything, the code creates **3 clean versions** of every photo:
1. **The Normal View:** Shrinks the image to a standard size ($48\times48$), fixes extreme dark/bright lighting, and smooths out camera noise.
2. **The Shadow-Killer View:** Strips away diagonal tree shadows and blinding headlight glare across the sign face.
3. **The Sharpened View:** If the camera took a blurry shot while driving fast, this view sharpens the edges so the numbers don't look like an unrecognizable smudge.

---

### Step 2: Measure the Sign (Feature Extraction)
The computer cannot look at pixels like a human. It needs numerical measurements that describe what makes each sign unique:

- **Edges & Shapes:** Checks the outer boundary. Is it circular (Classes 0, 1, 2, 4) or triangular (Class 3)?
- **Color Profile:** Checks if there's solid blue (immediately tells you it's Class 4: Go Straight) or a red ring with white inside (Classes 0, 1, 2).
- **The Digits ('20' vs '30'):** The hardest part. The code scans the bottom-half of the first digit to check if there is a flat horizontal line (the bottom of a '2') or a curved loop (the bottom of a '3').
- **Blur-Proof Texture:** Scans frequency patterns that don't change even when an image is out of focus.
- **Center Shapes:** Checks whether there's a truck picture inside (Class 2), a cross symbol (Class 3), an arrow (Class 4), or numbers (Classes 0 and 1).

---

### Step 3: Balance the Measurements (Variance Scaling)
The edge-detector generates thousands of measurements, while color only generates a few dozen.
- **The trap:** If you don't balance them, the computer will only pay attention to edges and completely ignore color and the subtle differences between digits.
- **The fix:** We dial down the overwhelming edge measurements and boost the weight of colors and digit strokes so everything gets an equal say.

---

### Step 4: The Decision Maker (RBF-SVM)
Now that the image is a balanced set of measurements, an **SVM (Support Vector Machine)** makes the call:
- **Head-to-head battles:** Instead of guessing all 5 at once, it runs 10 one-on-one matchups (e.g. Is it Class 0 or Class 1? Class 0 or Class 2? etc.).
- **Fixing the big dataset trap:** The training dataset has **2,220 images** of Speed 30, but only **210 images** of Speed 20. If you do nothing, the model gets lazy and guesses Speed 30 almost every time. We put a heavy penalty on missing Speed 20 so it actually looks for the digit '2'.

---

### Step 5: Safety Check & Final Voting (Probability Calibration)
- A raw SVM gives distance scores, not clean confidence percentages.
- We use **out-of-fold cross-validation** to teach the model how to turn its decisions into honest probabilities (like "95% sure it's Speed 20").
- If a photo was super blurry, the system pulls in all 3 cleaned views from Step 1 and lets them **vote together**. If one view was fooled by glare, the other two overrule it.

---

## 3. Why the "Track-Aware" Data Split Matters

When traffic sign data was recorded, a camera took **30 photos in a row** of each sign as the car drove by.
- **The cheating way (Random split):** If Frame 14 is in your training set and Frame 15 is in your test set, the background trees and sunlight are 100% identical. The model just memorizes the tree behind the sign and cheats its way to a fake 99% accuracy.
- **Our way (Track split):** Entire 30-frame video clips are kept together. If a sign was used for training, the test set never sees any photo from that sign. It is tested strictly on brand new signs it has never encountered.

---

## 4. How to Run It

### Run Predictions on Any Folder of Images
```bash
python predict.py --input-dir test_data/01_hard_unseen --output-csv predictions.csv
```
*Saves `predictions.csv`. If the images have names like `class0_...` or `..._c0_...`, it automatically prints your Accuracy and Weighted F1 right in the terminal.*

### Evaluate All 5 Test Sets at Once
```bash
python evaluate_all.py
```
*Tests the model on all ~11,000 test images and prints one clean summary table.*

### Retrain from Scratch
```bash
python train.py
```
*Runs the full training pipeline with clean progress bars and saves the ready-to-use model bundle to `models/v7/model.npz`.*

---

## 5. Performance Cheat Sheet

Tested across **11,096 images** in total:
- **Overall Accuracy:** **87.4%**
- **Clean Signs:** **98.2%**
- **Unseen Real-World Test Signs:** **100% (36/36 correct)**
- **Extreme Noise, Night & Rain:** **92.0%**
- **Heavy Motion Blur & Sensor Defects:** **79.6%**
- **Inference Speed:** Fast (~7 to 60 milliseconds per image on standard CPU).
