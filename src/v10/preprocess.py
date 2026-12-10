"""
V10 preprocessing -- "undo what can be undone, normalise what cannot".

    step                                 lecture   neutralises
    1. any PNG -> 3-channel uint8 BGR      L02     gray / RGBA / 16-bit inputs
    2. impulse-noise test -> median 3x3    L03     salt & pepper   (gated)
    3. crop the fixed 8 % border           L02     background clutter around the sign
    4. resize to 48 x 48                   L02     any size, up/down-scaling, aspect change
    5. L of CIELAB: percentile stretch     L02     dark / bright / low contrast / gamma / fog
                    + CLAHE (2.0, 4x4)             uneven lighting, half shadow, glare (local)

"Gated" = the median only runs when a measurement says salt & pepper is present, so a clean
image is never smoothed (a median on a clean image thins the 1-2 px digit strokes that
separate "20" from "30").

Every step is kept because REMOVING it lowers the score (sign-grouped CV on defect-filtered
images of unseen signs + the independent 05 stress set; docs/V10_DESIGN.md sec. 6):
    remove median gate      : CV-filtered -0.22, 05 stress -0.39  (salt&pepper 15 %: 91 -> 84 %)
    remove illumination norm: CV-filtered -0.55, suite -0.75
    remove CLAHE (stretch only): suite -0.29, glare 88 -> 84 %
    ADD margin crop         : CV-filtered +1.20, CV clean +0.43, every test set up
Tested and REMOVED / rejected (docs/V10_DESIGN.md sec. 11.1):
  * NL-means denoising: no measurable gain even after fixing its noise gate -- noisy training
    twins + HOG block normalisation already handle noise.
  * gray-world white balance: 05 stress -0.43 -- colour is a class cue, do not "correct" it.
  * sharpening / deconvolution: amplifies noise, creates halos that change HOG.
  * global histogram equalisation: one mapping cannot fix a half shadow; CLAHE is local.
  * segmentation / re-cropping on a colour mask: breaks under shadow and glare.
  * padding removal: helps padded images, hurts extreme gamma / JPEG; augmentation covers padding.
"""
import cv2
import numpy as np

SIZE = 48                      # GTSRB median sign size is ~44 px; HOG 6-px cells tile 48 exactly
MARGIN = 0.08                  # GTSRB crops keep a ~10 % (>= 5 px) border around the sign
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


# ------------------------------------------------------------------------------ 1
def to_bgr_uint8(img):
    if img.dtype == np.uint16:
        img = (img / 257.0).astype(np.uint8)
    elif img.dtype != np.uint8:
        x = img.astype(np.float32)
        img = np.clip(x * 255.0 if x.max() <= 1.0 else x, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    elif img.shape[2] == 1:
        img = cv2.cvtColor(img[..., 0], cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(img)


# ------------------------------------------------------------------------------ 2
def impulse_fraction(bgr):
    """Fraction of pixels that are (almost) pure black/white AND differ by > 60 grey levels
    from their 3x3 median: the signature of salt-and-pepper noise."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    med = cv2.medianBlur(g, 3)
    extreme = (g <= 12) | (g >= 243)
    outlier = np.abs(g.astype(np.int16) - med.astype(np.int16)) > 60
    return float(np.mean(extreme & outlier))


def remove_impulse_noise(bgr):
    p = impulse_fraction(bgr)
    if p > 0.08:                                   # heavy: two passes
        return cv2.medianBlur(cv2.medianBlur(bgr, 3), 3)
    if p > 0.01:
        return cv2.medianBlur(bgr, 3)
    return bgr


# ------------------------------------------------------------------------------ 3
def crop_margin(bgr, f=MARGIN):
    """Remove the fixed background border every GTSRB crop has. The 48x48 pixels are then
    spent on the sign itself (digits get ~20 % more pixels) and trees / sky / poles at the
    border stop adding edges to the HOG. 5 %, 8 % and 12 % score the same (within 0.1 pt);
    8 % is the safe middle that never cuts the sign of a normal crop."""
    h, w = bgr.shape[:2]
    dy, dx = int(round(f * h)), int(round(f * w))
    if h - 2 * dy < 8 or w - 2 * dx < 8:          # tiny image: keep everything
        return bgr
    return bgr[dy:h - dy, dx:w - dx]


# ------------------------------------------------------------------------------ 4
def resize_canonical(bgr, size=SIZE):
    """INTER_AREA when shrinking (averages -> no aliasing), INTER_CUBIC when enlarging."""
    h, w = bgr.shape[:2]
    interp = cv2.INTER_AREA if min(h, w) >= size else cv2.INTER_CUBIC
    return cv2.resize(bgr, (size, size), interpolation=interp)


# ------------------------------------------------------------------------------ 5
def normalise_illumination(bgr48):
    """Lightness only (CIELAB L), so hue is untouched:
    percentile stretch (1-99 %) fixes global dark/bright/low contrast,
    CLAHE (clip 2.0, 4x4 tiles of 12 px) fixes LOCAL problems: half shadow, glare spot."""
    lab = cv2.cvtColor(bgr48, cv2.COLOR_BGR2LAB)
    L = lab[..., 0].astype(np.float32)
    lo, hi = np.percentile(L, (1, 99))
    if hi - lo > 4:
        L = (L - lo) * 255.0 / (hi - lo)
    lab[..., 0] = _CLAHE.apply(np.clip(L, 0, 255).astype(np.uint8))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def preprocess(img):
    """Full chain: any image -> normalised 48x48 BGR uint8."""
    bgr = remove_impulse_noise(to_bgr_uint8(img))
    return normalise_illumination(resize_canonical(crop_margin(bgr)))
