"""
V10 features -- four general groups (stage 1) + three digit groups (stage 2), each kept by measurement.

  group        dims  what it captures                                  used by
  ----------   ----  ------------------------------------------------  ---------------------------
  hog          1764  HOG, 6x6-px cells on the 48x48 gray image:         stage 1 (5 classes), w .40
                     outline (circle / triangle) + inner symbol
  color          60  saturation-weighted hue histogram + colour         stage 1, w .14
                     statistics in 3 rings (centre / rim / outside)
  template      144  12x12 gray thumbnail, zero mean / unit std         stage 1, w .14
  lpq           256  Local Phase Quantization histogram of the          stage 1, w .14
                     central 28x28 area: BLUR-INVARIANT texture of
                     the inner symbol (digits / truck / cross / arrow)
  digit_signed 3528  SIGNED-gradient HOG (0-360 deg, 18 bins, 4-px      stage 2 (Speed 20 vs 30), w 1.0
                     cells) of the digit area (central 28x28 -> 32x32)
  haar_digit    232  Haar-like features (integral image), windows       stage 2, w 0.5
                     8 and 16 px, of the digit area
  digit_dog    1764  unsigned 4-px HOG of the Difference-of-Gaussians   stage 2, w 0.5
                     (sigma 0.8 - 2.4) image of the digit area

Stage 1: 2,224 numbers. Stage 2: 5,524 numbers. Total vector: 7,748.

Evidence (docs/V10_DESIGN.md sec. 7 and 11; CV = 5-fold grouped by physical sign, held-out images
scored after one unseen TA-suite filter):
  remove color     : CV -3.94   05 stress -2.11   -> the strongest cue
  remove hog       : CV -0.67   CV clean -0.85    -> the shape cue
  remove template  : CV -0.61   suite -0.42       -> blur / low-res cue
  add LPQ (digit area): CV +0.57, suite +0.28, official +0.18 (blur was the weakest family)
  stage 2, 5 x 80/20 by sign (clean / filtered weighted F1, Speed-20 recall filtered):
    unsigned digit HOG (V9)          98.40 / 91.51   63 %
    signed digit HOG                 98.51 / 92.08   66 %
    signed + Haar + DoG (V10)        98.53 / 92.18   66 %   -> 05 96.89 -> 97.19, suite 96.70 -> 97.06
Excluded: coarse HOG, LBP, spatial colour layout, LPQ in stage 2, Haar in stage 1 (CV -0.16),
SIFT / ORB / Harris, GLCM, Hu moments (docs/V10_DESIGN.md sec. 11).
"""
import cv2
import numpy as np

# HOG on 48x48: blocks of 2x2 cells (12x12 px), stride 6 px -> 7x7 blocks x 4 cells x 9 bins = 1764.
# Unsigned gradients (0-180 deg) -> a dark-on-light and a light-on-dark edge give the same
# histogram (a sign must be recognised in both polarities, e.g. blue sign with white arrow,
# image negative). L2-Hys block normalisation -> invariant to local brightness / contrast.
_HOG48 = cv2.HOGDescriptor((48, 48), (12, 12), (6, 6), (6, 6), 9)
# Digit HOG: 4x4-px cells (a digit stroke is ~2-3 px wide; 6-px cells blur "2" into "3")
_HOGD = cv2.HOGDescriptor((32, 32), (8, 8), (4, 4), (4, 4), 9)
# SIGNED digit HOG (0-360 deg, 18 bins of 20 deg, as in GTSRB's "HOG 2" baseline). Inside the
# speed-limit disc the digits are always dark on light, so the gradient SIGN tells the left flank
# of a stroke from the right one -> the open "2" and the closed "3" differ more.
_HOGD_S = cv2.HOGDescriptor((32, 32), (8, 8), (4, 4), (4, 4), 18, 1, -1, 0, 0.2, False, 64, True)

_yy, _xx = np.mgrid[0:48, 0:48].astype(np.float32)
_R = np.sqrt((_xx - 23.5) ** 2 + (_yy - 23.5) ** 2)
REGIONS = {"centre": _R < 11,                  # pictogram / digits / arrow
           "ring": (_R >= 11) & (_R < 20),     # red rim / blue disc body
           "outer": _R >= 20}                  # corners: background, triangle tips

FEATURE_GROUPS = [("hog", 1764), ("color", 60), ("template", 144), ("lpq", 256),
                  ("digit_signed", 3528), ("haar_digit", 232), ("digit_dog", 1764),
                  ("tri_signed", 3528), ("tri_haar", 232), ("tri_dog", 1764),
                  ("blue", 45)]
GROUP_SLICES, _i = {}, 0
for _n, _d in FEATURE_GROUPS:
    GROUP_SLICES[_n] = slice(_i, _i + _d)
    _i += _d
N_FEATURES = _i

MAIN_GROUPS = ("hog", "color", "template", "lpq", "blue")
# digit shape ONLY: no colour, no outline (see model.py), so the specialist cannot learn the
# 7 Speed-20 signs' lighting / background as a shortcut.
SPEC_GROUPS = ("digit_signed", "haar_digit", "digit_dog")
# 3 vs 6 (Priority / Uneven Road): the same three features on the inside of the triangle
TRI_GROUPS = ("tri_signed", "tri_haar", "tri_dog")
# Focus crops inside the 48x48 image (y0, y1, x0, x1) -- hyper-parameters, one per specialist.
# TRI_BOX sits lower and wider than the digit box: arrow = rows 21-37, bumps = rows 32-38.
DIGIT_BOX = (10, 38, 10, 38)
TRI_BOX = (14, 44, 8, 40)
# share of the RBF distance per group (renormalised over the groups a stage uses):
# stage 1: shape 0.40 : colour 0.14 : template 0.14 : lpq 0.14 -> 49 % / 17 % / 17 % / 17 %
# stage 2: signed HOG 1.0 : Haar 0.5 : DoG HOG 0.5            -> 50 % / 25 % / 25 %
GROUP_WEIGHTS = {"hog": 0.40, "color": 0.14, "template": 0.14, "lpq": 0.14,
                 "digit_signed": 1.0, "haar_digit": 0.5, "digit_dog": 0.5,
                 "tri_signed": 1.0, "tri_haar": 0.5, "tri_dog": 0.5,
                 "blue": 0.14}


def hog_features(gray):
    return _HOG48.compute(gray).ravel()


def color_features(bgr):
    """Per region: 12-bin hue histogram (15 deg bins) where each pixel votes with S*V
    (grey, white, black and dark pixels have no reliable hue -> almost no vote), plus
    8 statistics: mean r/g/b chromaticity, mean S, mean V, std V, % dark, % grey."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H = hsv[..., 0].astype(np.int32)
    S = hsv[..., 1].astype(np.float32) / 255.0
    V = hsv[..., 2].astype(np.float32) / 255.0
    b, g, r = [bgr[..., k].astype(np.float32) for k in range(3)]
    tot = b + g + r + 1e-3
    hbin = (H * 12) // 180
    feats = []
    for m in REGIONS.values():
        hist = np.bincount(hbin[m], weights=(S * V)[m], minlength=12)[:12].astype(np.float32)
        feats.append(hist / (m.sum() + 1e-6))
        feats.append(np.array([(r[m] / tot[m]).mean(), (g[m] / tot[m]).mean(), (b[m] / tot[m]).mean(),
                               S[m].mean(), V[m].mean(), V[m].std(),
                               (V[m] < 0.25).mean(), (S[m] < 0.15).mean()], np.float32))
    return np.concatenate(feats)                 # 3 x (12 + 8) = 60


_RING = (_R >= 8) & (_R < 20)
_TOP, _LEFT = _yy < 23.5, _xx < 23.5
# whole disc + the 4 quarters of the ring (a shadow or glare rarely covers all four)
BLUE_REGIONS = [_R < 20, _RING & _TOP & _LEFT, _RING & _TOP & ~_LEFT,
                _RING & ~_TOP & _LEFT, _RING & ~_TOP & ~_LEFT]


def blue_features(bgr):
    """Blue-versus-red balance (b-r)/(b+g+r) per region: 5 percentiles + share of weakly /
    clearly blue and red pixels. A ratio hardly changes when the photo gets darker, so it
    still sees the blue disc of a dark 'Go straight' where the S*V hue histogram is empty."""
    b, g, r = cv2.split(cv2.blur(bgr, (3, 3)).astype(np.float32))
    o = (b - r) / (b + g + r + 15.0)
    f = []
    for m in BLUE_REGIONS:
        v = o[m]
        f.append(np.percentile(v, (10, 25, 50, 75, 90)))
        f.append([(v > .03).mean(), (v > .10).mean(), (v < -.03).mean(), (v < -.10).mean()])
    return np.concatenate(f).astype(np.float32)          # 5 x 9 = 45


def template_features(gray):
    """'What the sign looks like from far away': survives heavy blur, JPEG, low resolution."""
    t = cv2.resize(gray, (12, 12), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    return (t - t.mean()) / (t.std() + 1e-3)


def _lpq_codes(gray, win=7):
    """8-bit LPQ code per pixel: signs of the real / imaginary parts of the local Fourier
    transform (win x win window, separable) at the 4 frequencies (a,0) (0,a) (a,a) (a,-a),
    a = 1/win. A centrally symmetric blur does not change this phase -> blur-invariant."""
    g = gray.astype(np.float32)
    r = (win - 1) // 2
    x = np.arange(-r, r + 1, dtype=np.float32)
    w0 = np.ones_like(x)
    w1 = np.exp(-2j * np.pi * x / win)
    code = np.zeros(g.shape, np.int32)
    for i, (row, col) in enumerate([(w1, w0), (w0, w1), (w1, w1), (w1, np.conj(w1))]):
        k = np.outer(col, row)
        re = cv2.filter2D(g, -1, np.real(k).astype(np.float32), borderType=cv2.BORDER_REFLECT)
        im = cv2.filter2D(g, -1, np.imag(k).astype(np.float32), borderType=cv2.BORDER_REFLECT)
        code |= ((re > 0).astype(np.int32) << (2 * i)) | ((im > 0).astype(np.int32) << (2 * i + 1))
    return code


def lpq_features(gray):
    """256-bin normalised histogram of the LPQ codes in the central 28x28 area."""
    h = np.bincount(_lpq_codes(gray)[10:38, 10:38].ravel(), minlength=256).astype(np.float32)
    return h / h.sum()


def _core32(gray, box=DIGIT_BOX):
    """Focus crop (default: central 28x28 area, the digits) resized to 32x32."""
    y0, y1, x0, x1 = box
    return cv2.resize(np.ascontiguousarray(gray[y0:y1, x0:x1]), (32, 32), interpolation=cv2.INTER_CUBIC)


def digit_signed_features(gray, box=DIGIT_BOX):
    """Signed-gradient HOG of the digit area (3528 dims)."""
    return _HOGD_S.compute(_core32(gray, box)).ravel()


def dog(gray, s1=0.8, s2=2.4):
    """Difference of Gaussians (band-pass): removes smooth lighting gradients and fine noise,
    keeps structures of digit-stroke width; re-centred and contrast-normalised to uint8."""
    g = gray.astype(np.float32)
    d = cv2.GaussianBlur(g, (0, 0), s1) - cv2.GaussianBlur(g, (0, 0), s2)
    d = (d - d.mean()) / (d.std() + 1e-3)
    return np.clip(d * 40 + 128, 0, 255).astype(np.uint8)


def digit_dog_features(gray, box=DIGIT_BOX):
    """Digit HOG computed on the DoG image (1764 dims)."""
    return _HOGD.compute(_core32(dog(gray), box)).ravel()


def _haar(gray, scales):
    """Haar-like features (Viola & Jones 2001) from an integral image. For every square window
    of size s (stride s/2): 2-rect left-right, 2-rect top-bottom, 3-rect centre-minus-sides,
    4-rect diagonal. Each value / (window area * image std): invariant to brightness and
    contrast. Std floor 4 (a flat, fogged-out image has std ~ 0); values clipped to +-8."""
    g = gray.astype(np.float64)
    ii = cv2.integral(g)
    sd = max(g.std(), 4.0)
    H, W = g.shape

    def S(y0, x0, y1, x1):
        return ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]

    out = []
    for s in scales:
        h2, t = s // 2, s // 3
        for y in range(0, H - s + 1, s // 2):
            for x in range(0, W - s + 1, s // 2):
                a = s * s * sd
                L, R = S(y, x, y + s, x + h2), S(y, x + h2, y + s, x + s)
                T, B = S(y, x, y + h2, x + s), S(y + h2, x, y + s, x + s)
                C = S(y, x + t, y + s, x + s - t)
                tl, br = S(y, x, y + h2, x + h2), S(y + h2, x + h2, y + s, x + s)
                tr, bl = S(y, x + h2, y + h2, x + s), S(y + h2, x, y + s, x + h2)
                out += [(L - R) / a, (T - B) / a, (2 * C - (L + R)) / a,
                        ((tl + br) - (tr + bl)) / a]
    return np.clip(np.array(out, np.float32), -8, 8)


def haar_digit_features(gray, box=DIGIT_BOX):
    """Haar-like features of the digit area, windows 8 and 16 px (232 dims)."""
    return _haar(_core32(gray, box), (8, 16))


def extract(bgr48):
    """48x48 BGR (output of preprocess) -> 1-D float32 vector of N_FEATURES numbers."""
    gray = cv2.cvtColor(bgr48, cv2.COLOR_BGR2GRAY)
    v = np.concatenate([hog_features(gray), color_features(bgr48), template_features(gray),
                        lpq_features(gray), digit_signed_features(gray),
                        haar_digit_features(gray), digit_dog_features(gray),
                        digit_signed_features(gray, TRI_BOX), haar_digit_features(gray, TRI_BOX),
                        digit_dog_features(gray, TRI_BOX), blue_features(bgr48)]).astype(np.float32)
    return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
