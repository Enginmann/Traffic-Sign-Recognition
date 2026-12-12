# Traffic Sign Recognition: Technical Report

**Team 9**: Emad Adham (91240486), Omar Ahmed (91240494), Omar Abdelaziz (91240513), Mohamed Amir (91240638)

## Summary

Our system classifies a cropped photo of a German traffic sign into one of 7 classes, using only classical image processing and classical machine learning. It cleans the image, describes it with hand-designed features, and classifies it with three support vector machines (SVMs): one that chooses among all 7 signs, and two specialists for the pairs that are hardest to tell apart.

On 1,650 images of physical signs the model had never seen, it reaches **98.36 % accuracy and a weighted F1 of 98.35 %**.

| Label | Sign | Appearance |
|:---:|---|---|
| 0 | Speed limit 20 | red ring, white centre, "20" |
| 1 | Speed limit 30 | red ring, white centre, "30" |
| 2 | No heavy trucks | red ring, white centre, truck |
| 3 | Priority at the next intersection | red triangle, upright arrow with a crossbar |
| 4 | Go straight | blue disc, white arrow |
| 5 | Stop (extension) | red octagon, "STOP" |
| 6 | Uneven road (extension) | red triangle, two low bumps |

## 1. How the pipeline developed

| Version | What changed | What we learned |
|---|---|---|
| **V7** | One SVM, 14 feature groups, about 12 preprocessing steps | 99.69 % on clean images but 94.71 % in Phase 0. Defects decide the score, not clean accuracy |
| **V8** | Simpler preprocessing, 5 feature groups, separate 20-vs-30 SVM | Fewer, well-chosen steps were better. A specialist fixes the speed-limit confusion |
| **V9** | 8 % border crop, LPQ texture, two damaged copies of every image | Every physical sign must be seen with defects during training |
| **V10 (Phase 1)** | Stronger 20-vs-30 specialist: signed HOG, Haar-like, DoG HOG | Three different views of the digit beat one |
| **V10 extended (7 classes)** | Stop and Uneven Road, 3-vs-6 specialist, shadow / rain / flare copies, blue-versus-red feature | The specialist idea carries over to new look-alike pairs |

On unseen signs with one added defect, weighted F1 rose from 88.09 (V8) to 91.51 (V9) and 92.18 (V10), measured on the original five classes.

## 2. The data and its two traps

| Class | 0 | 1 | 2 | 3 | 4 | 5 | 6 | Total |
|---|---|---|---|---|---|---|---|---|
| Images | 210 | 2,220 | 2,010 | 1,320 | 1,200 | 780 | 390 | 8,130 |
| Physical signs | 7 | 74 | 67 | 44 | 40 | 26 | 13 | 271 |

**Images are not independent.** Each physical sign was filmed as about 30 nearly identical frames. A random split would put frames of the same sign in both training and test and inflate the score. We therefore always split **by physical sign**.

**Classes are unbalanced.** Speed 30 has more than ten times as many images as Speed 20, and Speed 20 comes from only 7 signs. We handle this with more augmented copies for small classes and with balanced class weights in the SVMs.

## 3. The final pipeline

```mermaid
flowchart TD
    A[Input PNG] --> B[Preprocessing<br/>median if noisy, crop 8 %, 48x48, lightness correction]
    B --> C[Main features: 2,269 numbers<br/>HOG, colour, thumbnail, LPQ, blue vs red]
    C --> D{Main SVM<br/>7 classes}
    D -- 0 or 1 --> E{20-vs-30 SVM<br/>digit area}
    D -- 2, 4 or 5 --> H[Final answer]
    D -- 3 or 6 --> F{3-vs-6 SVM<br/>inside of the triangle}
    E --> H
    F --> H
    H --> I[predictions.csv]
```

Each image passes through the main SVM and at most one specialist.

## 4. Preprocessing: how we handle defects

| Step | Defect it handles | Why this choice | Evidence (weighted F1 points, unseen signs with a defect) |
|---|---|---|---|
| 3×3 median filter, **only when impulse noise is detected** | Salt-and-pepper noise | A median on a clean image erases thin digit strokes, so it must not always run | Removing it: −0.22 |
| Crop 8 % of each border | Background clutter | The digits get more pixels and background edges leave the features | Adding it: +1.20 |
| Resize to 48×48 | Different image sizes | Close to the typical sign size; HOG cells fit exactly | Required |
| Percentile stretch, then CLAHE, on lightness | Dark, foggy, shadowed and glared images | The stretch corrects the whole image; CLAHE corrects local areas | Removing both: −0.55 |

Defects that cannot be removed, such as occlusion, blur, rain and flare, are handled by training on them (section 7).

**Tried and rejected:** non-local-means denoising (no gain), grey-world white balance (it distorts colour, which identifies the class), global histogram equalisation (it cannot fix a half shadow), and segmenting the sign by colour (the mask fails under shadow and glare; −1.7 points on clean test images).

## 5. Why these colour spaces

| Colour space | Where | Why |
|---|---|---|
| **BGR** | Loading, colour ratios | OpenCV's native format |
| **CIELAB** | Lighting correction | Lightness is a separate channel, so we correct the light without changing the hue |
| **HSV** | Colour histograms | Hue names the colour directly: red ring or blue disc. Votes are weighted by saturation × value, because the hue of grey or dark pixels is unreliable |
| **Greyscale** | HOG, LPQ, Haar, DoG | Shape depends on edges, not colour |
| **Ratio (B − R) / (B + G + R)** | Blue-versus-red feature | A ratio changes little when the photo gets darker |

## 6. Why these features

### 6.1 Main SVM (2,269 numbers)

| Feature | Size | What it captures | Evidence |
|---|---|---|---|
| **HOG** | 1,764 | Outline and symbol shape; block normalisation reduces lighting effects | Removing it: −0.67 |
| **Colour in rings** | 60 | Hue in the centre, rim and corners | Removing it: −3.94 (strongest cue) |
| **12×12 thumbnail** | 144 | Overall look; survives heavy blur | Removing it: −0.61 |
| **LPQ** | 256 | Texture that symmetric blur does not change | Adding it: +0.57 |
| **Blue versus red** (extension) | 45 | Weak blue in dark photos, for the whole disc and each quarter of the ring | Section 8.4 |

The first four were measured on the five Phase 1 classes. Each group is scaled to a fixed share of the SVM's distance, so HOG does not dominate only because it has the most numbers: 41.7 % for HOG and 14.6 % for each other group.

### 6.2 Specialists (5,524 numbers each)

Both specialists see only a crop of the inner symbol, without outline or colour, so they cannot rely on background or lighting.

| Feature | Why it helps |
|---|---|
| **Signed HOG** | Keeps the direction from dark to light, which separates the open "2" from the closed "3" |
| **Haar-like features** | Compare the brightness of neighbouring blocks; stable under noise and blur |
| **HOG of a Difference of Gaussians** | Keeps details of stroke width and removes smooth shading |

**How the two specialists differ.** They are two separate SVMs with the same design: the three features above, PCA with 150 components, and C = 10. Each is trained only on its own two classes and looks where those two signs differ.

| | 20-vs-30 SVM | 3-vs-6 SVM |
|---|---|---|
| Runs when the main SVM answers | 0 or 1 | 3 or 6 |
| Same in both signs | Red ring, white centre, the "0" | Red triangle, white centre |
| Different | The digit "2" or "3" | An upright arrow or two low bumps |
| Crop in the 48×48 image | Rows 10–38, columns 10–38 | Rows 14–44, columns 8–40 |
| Why this crop | The digits are in the centre of the disc | The symbol sits low in the triangle, and the bumps are wide |
| Training samples, with copies | 19,710 | 14,790 |
| Decision threshold | −0.5: favours 30, which is far more common | 0: favours neither class |

**Why not one specialist for all four classes?** The main SVM already separates discs from triangles well. Two small problems, each with its own crop, let each SVM concentrate on one difference. For 3 versus 6, the triangle crop scored 95.33 under extra damage, against 94.37 with the digit crop (section 8.2). We did not test a single four-class specialist.

**Tried and rejected:** LBP (no consistent gain), SIFT / ORB / Harris (few stable keypoints on small blurred signs), and Hu moments (they need a clean segmentation).

## 7. Training with damaged copies

Every real image is used once unchanged, plus K general copies and K copies with the new damage types. Small classes get a larger K.

| Class | 0 | 1 | 2 | 3 | 4 | 5 | 6 | Total |
|---|---|---|---|---|---|---|---|---|
| K (of each kind) | 20 | 2 | 2 | 2 | 2 | 4 | 10 | |
| Training samples | 8,610 | 11,100 | 10,050 | 6,600 | 6,000 | 7,020 | 8,190 | 57,570 |

- **General copies:** blur, noise, lighting, colour, geometry, low resolution, occlusion and weather.
- **New damage copies (extension):** shadow polygons, rain streaks and sun flare. A quarter combine two effects, and a quarter are stronger. Every second copy is also slightly rotated, scaled and shifted.

Without any augmentation, the five-class model scored 80.72 on damaged images of unseen signs; with two general copies per image it scored 90.94.

## 8. The two-hour extension

**The task:** add Stop (5) and Uneven Road (6) without making the original five classes worse.

### 8.1 Adding the classes
The training code reads every numbered folder, so the main SVM became a 7-class SVM without a new design. Preprocessing did not need to change.

### 8.2 A specialist for 3 versus 6
**Problem:** Priority and Uneven Road have the same red triangle and differ only in the small symbol inside. In our first 7-class model, 17 Priority images with simulated damage were read as Uneven Road.

**Solution:** the same idea as 20 versus 30: a separate SVM that sees only the inside of the triangle. We compared features on unseen signs (balanced accuracy):

| Features and crop | Images as given | With extra damage |
|---|---|---|
| Ordinary unsigned HOG | 97.10 | 90.15 |
| Signed HOG + Haar + DoG, centre crop | **99.18** | 94.37 |
| Signed HOG + Haar + DoG, lower crop | 99.09 | 94.94 |
| **Signed HOG + Haar + DoG, wide crop (used)** | 99.06 | **95.33** |

We chose the wide crop because it was best under damage; the three crops are close on normal images.

### 8.3 Shadow, rain and flare copies
**Problem:** these effects appear in the sample images we were given, and our general copies covered them only partly.

**Solution:** the new damage copies described in section 7. On the five-class model, the score on images with our own simulation of this damage rose from 97.01 to 98.58, while the clean score stayed at 99.96.

### 8.4 A blue feature for Go straight
**Problem:** Go straight had the most mistakes in our test (16 of 29). A check of the main SVM on the same test signs traced them to two very dark signs whose blue had nearly disappeared. Our colour histogram gives dark pixels almost no vote. Giving that histogram more weight did not help in our check.

**Solution:** a blue-versus-red ratio, measured on the whole disc and on each quarter of the ring, because damage rarely covers all four quarters.

**Result:** Go straight improved from 224 to 226 correct out of 240, and the total from 98.24 % to 98.36 %. This is a gain of two images, so we treat it as a small improvement and not as proof.

### 8.5 How we protected the original classes
- The preprocessing and the original features are calculated exactly as in Phase 1.
- The 20-vs-30 specialist keeps its design and its threshold.
- The 3-vs-6 specialist runs only when the main SVM answers 3 or 6, so it cannot change any other answer.
- Our first 7-class model, before these additions, kept a weighted F1 of 99.93 on the clean official images of the original five classes, against 99.96 in Phase 1. We did not repeat that measurement for the final version.

## 9. Why this classifier

We use an **SVM with an RBF kernel** (C = 10, balanced class weights), after standardisation and PCA (200 components for the main SVM, 150 for each specialist). PCA removes repeated information between neighbouring HOG cells and speeds up the SVM.

Comparison on the five Phase 1 classes with the same features (an earlier version of the pipeline):

| Classifier | Clean test images | Images with camera defects |
|---|---|---|
| **RBF-SVM** | **97.48** | **93.09** |
| Logistic regression | 97.26 | 91.29 |
| Linear SVM | 97.31 | 90.70 |
| k-nearest neighbours | 96.36 | 86.23 |
| Random forest | 96.33 | 86.07 |

On clean images the methods are close. On damaged images the RBF-SVM is clearly better, because its boundary can be curved.

**Why specialists and not one SVM:** adding the 20-vs-30 specialist raised the five-class score from 97.54 to 99.96 on clean test images, and from 85.57 to 88.09 on unseen signs with a defect.

**Why the 20-vs-30 threshold is −0.5 and not 0:** Speed 30 is far more common than Speed 20. When the digit cannot be read, 30 is the better guess. The value −0.5 was the best of five tested. The 3-vs-6 specialist uses 0.

## 10. Results on all 7 classes

**Method:** one 80/20 split by physical sign: 6,480 real images for training (46,080 samples with copies) and 1,650 real images from 55 unseen signs for testing. No copy of a test sign was used in training. The submitted model uses the same settings and is trained on all 8,130 images.

| Accuracy | Weighted F1 | Macro F1 |
|---|---|---|
| **98.36 %** | **98.35 %** | **97.49 %** |

### Per-class performance (%)

| Class | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| 0 Speed 20 | 100.00 | 86.67 | 92.86 | 30 |
| 1 Speed 30 | 97.81 | 99.33 | 98.57 | 450 |
| 2 No heavy trucks | 98.47 | 98.72 | 98.59 | 390 |
| 3 Priority | 99.26 | 99.63 | 99.45 | 270 |
| 4 Go straight | 100.00 | 94.17 | 97.00 | 240 |
| 5 Stop | 98.36 | 100.00 | 99.17 | 180 |
| 6 Uneven Road | 93.75 | 100.00 | 96.77 | 90 |

### Confusion matrix (rows: true class, columns: predicted class)

| | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| **0** | **26** | 3 | 0 | 0 | 0 | 0 | 1 |
| **1** | 0 | **447** | 2 | 0 | 0 | 1 | 0 |
| **2** | 0 | 2 | **385** | 1 | 0 | 1 | 1 |
| **3** | 0 | 0 | 0 | **269** | 0 | 0 | 1 |
| **4** | 0 | 5 | 4 | 1 | **226** | 1 | 3 |
| **5** | 0 | 0 | 0 | 0 | 0 | **180** | 0 |
| **6** | 0 | 0 | 0 | 0 | 0 | 0 | **90** |

- **The new classes work:** every Stop and Uneven Road test image was recognised.
- **The 3-vs-6 pair is well separated:** 1 mistake in 360 images.
- **Speed 20 is the weakest class by recall:** 3 of its 4 mistakes were read as Speed 30, the direction our threshold favours.
- **Go straight has the most mistakes (14 of 27),** mostly read as Speed 30 or No heavy trucks.

## 11. Limitations

- **One split.** The 7-class result comes from a single 80/20 split, so differences of a few images are not conclusive. We also looked at this split's mistakes when designing the blue feature, so its result may be slightly optimistic.
- **Few signs in the small classes.** The 30 Speed 20 test images show one physical sign.
- **Simulated damage.** Our shadow, rain and flare copies imitate the effects; real ones may differ.
- **Fixed crops.** The specialists expect the symbol near its usual position, so a large shift or rotation hurts them.
- **A specialist cannot fix a wrong group.** If the main SVM reads a Priority sign as Stop, the 3-vs-6 SVM never runs.

## 12. Running the system

```
pip install -r requirements.txt
python predict.py --input-dir <folder of .png images> --output-csv predictions.csv
```

It needs Python 3.13 and a CPU, with no network access. Only `.png` files are read, and an unreadable image receives class 1 so that one bad file cannot stop the run.

| File | Role |
|---|---|
| `predict.py` | Entry point |
| `src/v10/preprocess.py` | Section 4 |
| `src/v10/features.py` | Sections 5 and 6, including both specialist crops |
| `src/v10/augment.py`, `ta_damage.py`, `build_dataset.py` | Section 7 |
| `src/v10/model.py`, `train.py` | Section 9 |
| `models/v10/model.joblib` | The trained model |
