"""
degradations.py  --  V7 multi-condition training augmentation (classical, no DL).

Every function: f(img_bgr_uint8, rng, severity in [0,1]) -> img_bgr_uint8 (same size).
`random_degrade(img, rng)` chains 1-3 random degradations with random severities
and (optionally) a final geometric jitter.  Always pass a np.random.Generator
with a fixed seed so training is reproducible.

IMPORTANT: use this ONLY to build TRAINING data (parent-track grouped!).
For evaluation use a DIFFERENT seed and different parameter grid, otherwise you
re-create the "tuned on the benchmark" trap.
"""
import cv2
import numpy as np


def _u8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------- blur family
def motion_blur(img, rng, s=0.5, angle=None):
    h, w = img.shape[:2]
    length = int(round(3 + s * 0.30 * max(h, w)))          # ~3 .. 0.3*size px
    length = max(3, length | 1)
    ang = rng.uniform(0, 180) if angle is None else angle
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), ang, 1.0)
    k = cv2.warpAffine(k, M, (length, length))
    k /= max(k.sum(), 1e-6)
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)


def defocus_blur(img, rng, s=0.5):
    r = 1 + s * 0.08 * max(img.shape[:2])
    ksz = int(2 * np.ceil(r) + 1)
    k = np.zeros((ksz, ksz), np.float32)
    cv2.circle(k, (ksz // 2, ksz // 2), int(round(r)), 1.0, -1)
    k /= k.sum()
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)


def gaussian_blur(img, rng, s=0.5):
    sig = 0.6 + s * 3.0
    return cv2.GaussianBlur(img, (0, 0), sig)


# ------------------------------------------------------------------- occlusion
def occlusion(img, rng, s=0.5):
    """Random rectangle / ellipse / stripe anywhere (NOT only centre)."""
    h, w = img.shape[:2]
    out = img.copy()
    frac = 0.05 + s * 0.40                                   # 5% .. 45% of area
    kind = rng.integers(0, 3)
    col = tuple(int(c) for c in rng.integers(0, 256, 3)) if rng.random() < 0.6 \
        else (int(rng.choice([0, 255])),) * 3
    area = frac * h * w
    if kind == 0:                                            # rectangle
        ar = rng.uniform(0.5, 2.0)
        bw = int(np.clip(np.sqrt(area * ar), 3, w)); bh = int(np.clip(area / max(bw, 1), 3, h))
        x0 = int(rng.integers(0, max(w - bw, 1))); y0 = int(rng.integers(0, max(h - bh, 1)))
        cv2.rectangle(out, (x0, y0), (x0 + bw, y0 + bh), col, -1)
    elif kind == 1:                                          # ellipse
        a = int(np.clip(np.sqrt(area / np.pi) * rng.uniform(0.7, 1.4), 2, w))
        b = int(np.clip(area / (np.pi * max(a, 1)), 2, h))
        cx = int(rng.integers(0, w)); cy = int(rng.integers(0, h))
        cv2.ellipse(out, (cx, cy), (a, b), float(rng.uniform(0, 180)), 0, 360, col, -1)
    else:                                                    # bar / stripe (pole, wire)
        th = max(2, int(frac * 0.5 * min(h, w)))
        if rng.random() < 0.5:
            y0 = int(rng.integers(0, max(h - th, 1))); out[y0:y0 + th, :] = col
        else:
            x0 = int(rng.integers(0, max(w - th, 1))); out[:, x0:x0 + th] = col
    return out


# ----------------------------------------------------------------------- noise
def gaussian_noise(img, rng, s=0.5):
    sigma = 4 + s * 46
    return _u8(img.astype(np.float32) + rng.normal(0, sigma, img.shape))


def salt_pepper(img, rng, s=0.5):
    p = 0.005 + s * 0.12
    out = img.copy()
    m = rng.random(img.shape[:2])
    out[m < p / 2] = 0
    out[m > 1 - p / 2] = 255
    return out


def poisson_noise(img, rng, s=0.5):
    scale = np.interp(s, [0, 1], [60.0, 6.0])               # lower = noisier
    return _u8(rng.poisson(img.astype(np.float32) / 255.0 * scale) / scale * 255.0)


def jpeg(img, rng, s=0.5):
    q = int(np.interp(s, [0, 1], [60, 8]))
    ok, enc = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else img


# --------------------------------------------------------------- illumination
def gamma_contrast(img, rng, s=0.5):
    g = np.exp(rng.uniform(-1, 1) * (0.3 + 1.2 * s))        # <1 bright, >1 dark
    c = np.interp(s, [0, 1], [1.0, 0.25]) if rng.random() < 0.5 else 1.0
    x = (img.astype(np.float32) / 255.0) ** g
    x = (x - 0.5) * c + 0.5
    return _u8(x * 255)


def deep_night(img, rng, s=0.5):
    x = img.astype(np.float32) * np.interp(s, [0, 1], [0.35, 0.05])
    x += rng.normal(0, 1.0 + 3 * s, img.shape)
    return _u8(x)


def glare(img, rng, s=0.5):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    rad = rng.uniform(0.3, 0.9) * max(h, w)
    g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rad ** 2))[..., None]
    add = (60 + 200 * s) * g
    flat = np.interp(s, [0, 1], [0.0, 0.5])                  # global wash-out
    x = img.astype(np.float32) * (1 - flat) + 255 * flat + add
    return _u8(x)


def shadow(img, rng, s=0.5):
    """Half / diagonal hard-or-soft shadow."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    th = rng.uniform(0, np.pi)
    d = (xx - w / 2) * np.cos(th) + (yy - h / 2) * np.sin(th)
    soft = rng.uniform(0.5, 0.25 * max(h, w))
    m = 1 / (1 + np.exp(-d / soft))
    dark = np.interp(s, [0, 1], [0.7, 0.15])
    return _u8(img.astype(np.float32) * (1 - m * (1 - dark))[..., None])


def fog(img, rng, s=0.5):
    a = 0.3 + 0.6 * s
    grey = rng.uniform(150, 220)
    return _u8(img.astype(np.float32) * (1 - a) + grey * a)


def rain(img, rng, s=0.5):
    h, w = img.shape[:2]
    layer = np.zeros((h, w), np.float32)
    n = int(5 + s * 0.6 * w)
    ang = rng.uniform(-25, 25)
    for _ in range(n):
        x, y = rng.integers(0, w), rng.integers(0, h)
        L = rng.integers(max(3, h // 8), max(4, h // 3))
        dx = int(L * np.sin(np.radians(ang))); dy = int(L * np.cos(np.radians(ang)))
        cv2.line(layer, (int(x), int(y)), (int(x + dx), int(y + dy)), 1.0, 1)
    layer = cv2.GaussianBlur(layer, (0, 0), 0.7)
    a = (0.25 + 0.5 * s) * layer[..., None]
    return _u8(img.astype(np.float32) * (1 - a) + 235 * a)


def color_cast(img, rng, s=0.5):
    gains = 1 + rng.uniform(-1, 1, 3) * (0.1 + 0.35 * s)
    return _u8(img.astype(np.float32) * gains)


def vignette(img, rng, s=0.5):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    m = 1 - np.clip(r - 0.4, 0, None) * (0.3 + 0.6 * s)
    return _u8(img.astype(np.float32) * m[..., None])


# ----------------------------------------------------------------- resolution
def low_res(img, rng, s=0.5):
    h, w = img.shape[:2]
    tgt = int(np.interp(s, [0, 1], [32, 10]))
    small = cv2.resize(img, (tgt, tgt), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


# ------------------------------------------------------------------- geometry
def perspective(img, rng, s=0.5, yaw=None, pitch=None, roll=None):
    """Yaw/pitch/roll via homography (corners squeezed).  s=1 -> up to ~40 deg."""
    h, w = img.shape[:2]
    mx = np.interp(s, [0, 1], [8, 40])
    yaw = rng.uniform(-mx, mx) if yaw is None else yaw
    pitch = rng.uniform(-mx, mx) if pitch is None else pitch
    roll = rng.uniform(-0.6 * mx, 0.6 * mx) if roll is None else roll
    ky, kp = np.tan(np.radians(yaw)) * 0.35, np.tan(np.radians(pitch)) * 0.35
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src.copy()
    # yaw: one vertical edge shrinks; pitch: one horizontal edge shrinks
    dst[0, 1] += ky * h * (1 if ky > 0 else 0); dst[3, 1] -= ky * h * (1 if ky > 0 else 0)
    dst[1, 1] += -ky * h * (1 if ky < 0 else 0); dst[2, 1] -= -ky * h * (1 if ky < 0 else 0)
    dst[0, 0] += kp * w * (1 if kp > 0 else 0); dst[1, 0] -= kp * w * (1 if kp > 0 else 0)
    dst[3, 0] += -kp * w * (1 if kp < 0 else 0); dst[2, 0] -= -kp * w * (1 if kp < 0 else 0)
    R = cv2.getRotationMatrix2D((w / 2, h / 2), roll, 1.0)
    dst = cv2.transform(dst[None], R)[0].astype(np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, H, (w, h), borderMode=cv2.BORDER_REPLICATE)


def geom_jitter(img, rng, rot=10, scale=0.10, shift=0.06):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-rot, rot),
                                1 + rng.uniform(-scale, scale))
    M[:, 2] += rng.uniform(-shift, shift, 2) * (w, h)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def black_border(img, rng, s=0.5):
    """Brief's sample icons have black corners / caption margins -> robustness to padding."""
    h, w = img.shape[:2]
    p = int(rng.uniform(0.03, 0.25) * min(h, w))
    out = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------- registry
FAMILIES = {
    "blur":     [motion_blur, motion_blur, defocus_blur, gaussian_blur],
    "occl":     [occlusion],
    "noise":    [gaussian_noise, salt_pepper, poisson_noise, jpeg],
    "light":    [gamma_contrast, deep_night, glare, shadow, fog, color_cast, vignette],
    "weather":  [rain],
    "res":      [low_res],
    "geom":     [perspective, perspective, black_border],
}
FAMILY_P = {"blur": .22, "occl": .16, "noise": .16, "light": .26, "weather": .04,
            "res": .06, "geom": .10}


def random_degrade(img, rng, max_ops=3, p_clean=0.12, return_tags=False):
    """Chain 1..max_ops random degradations from DIFFERENT families."""
    tags = []
    if rng.random() < p_clean:
        out = geom_jitter(img, rng)
        return (out, ["clean"]) if return_tags else out
    fams = list(FAMILY_P)
    p = np.array([FAMILY_P[f] for f in fams]); p /= p.sum()
    n = int(rng.integers(1, max_ops + 1))
    chosen = rng.choice(len(fams), size=min(n, len(fams)), replace=False, p=p)
    out = img
    # geometry first, pixel-level corruption last (like a real camera chain)
    chosen = sorted(chosen, key=lambda i: 0 if fams[i] == "geom" else 1)
    for i in chosen:
        fn = FAMILIES[fams[i]][int(rng.integers(0, len(FAMILIES[fams[i]])))]
        s = float(rng.beta(1.3, 1.3))
        out = fn(out, rng, s)
        tags.append(f"{fn.__name__}:{s:.2f}")
    out = geom_jitter(out, rng)
    return (out, tags) if return_tags else out


if __name__ == "__main__":                      # smoke test
    rng = np.random.default_rng(0)
    base = np.full((48, 48, 3), 200, np.uint8)
    cv2.circle(base, (24, 24), 20, (0, 0, 220), 4)
    cv2.putText(base, "20", (10, 31), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 2)
    for fam in FAMILIES.values():
        for fn in fam:
            o = fn(base, rng, 0.8)
            assert o.shape == base.shape and o.dtype == np.uint8, fn.__name__
    for _ in range(300):
        o = random_degrade(base, rng)
        assert o.shape == base.shape and o.dtype == np.uint8
    print("degradations OK")
