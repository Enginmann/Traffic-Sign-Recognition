"""
Extra training damage in the style of the TA's images: shadow polygons, rain streaks, sun flare.
Used by build_dataset.py on our own training images only (plain OpenCV, fixed seed per image).
Each copy gets one effect (25 %: two); 25 % are stronger than the samples we measured.
"""
import cv2
import numpy as np


def _u8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def ta_shadow(img, rng, hard=False):
    """1-3 dark polygons; everything outside them is unchanged."""
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    keep = rng.uniform(0.02, 0.35) if hard else rng.uniform(0.15, 0.50)
    for _ in range(int(rng.integers(1, 3 if not hard else 4))):
        n = 5 if rng.random() < 0.8 else int(rng.integers(3, 8))
        pts = np.stack([rng.integers(0, w + 1, n), rng.integers(0, h + 1, n)], 1).astype(np.int32)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [pts], 1)
        out[mask > 0] *= keep
        if rng.random() < 0.6:
            break
    return _u8(out)


def ta_rain(img, rng, hard=False):
    """Darker image + slanted, blurred bright streaks."""
    h, w = img.shape[:2]
    layer = np.zeros((h, w), np.float32)
    slant = rng.uniform(-0.7, 0.7)
    length = max(2.0, h * rng.uniform(0.08, 0.30 if not hard else 0.40))
    n = int(rng.integers(8, 26 if not hard else 50))
    thick = max(1, int(round(min(h, w) * rng.uniform(0.02, 0.05))))
    for _ in range(n):
        x, y = rng.uniform(-0.1 * w, 1.1 * w), rng.uniform(-0.1 * h, h)
        cv2.line(layer, (int(x), int(y)), (int(x + slant * length), int(y + length)), 1.0, thick)
    if rng.random() < 0.8:
        layer = cv2.blur(layer, (3, 3))
    a = layer[..., None] * rng.uniform(0.55, 1.0)
    dark = rng.uniform(0.80, 0.95) if rng.random() < 0.7 else rng.uniform(0.5, 1.0)
    return _u8(img.astype(np.float32) * dark * (1 - a) + rng.uniform(170, 240) * a)


def ta_flare(img, rng, hard=False):
    """White discs around one point, stronger towards the centre, plus a few faint discs."""
    h, w = img.shape[:2]
    d = max(h, w)
    out = img.astype(np.float32)
    cx, cy = rng.uniform(0, w), rng.uniform(0, h if hard else 0.9 * h)
    ang = rng.uniform(0, 2 * np.pi)
    for _ in range(int(rng.integers(0, 8))):
        t = rng.uniform(-1, 1) * d
        c = (int(cx + t * np.cos(ang)), int(cy + t * np.sin(ang)))
        r = max(1, int(d * rng.uniform(0.04, 0.35)))
        disc = np.zeros((h, w), np.float32)
        cv2.circle(disc, c, r, 1.0, -1)
        a = disc[..., None] * rng.uniform(0.05, 0.25)
        out = out * (1 - a) + (255 - rng.uniform(0, 60, 3)) * a
    R = d * (rng.uniform(0.25, 1.5) if not hard else rng.uniform(0.6, 2.2))
    n = int(rng.integers(3, 10))
    p = rng.uniform(1.0, 3.0)
    top = rng.uniform(0.3, 1.0) if not hard else rng.uniform(0.6, 1.0)
    for i in range(n):
        disc = np.zeros((h, w), np.float32)
        cv2.circle(disc, (int(cx), int(cy)), max(1, int(R * (n - i) / n)), 1.0, -1)
        a = disc[..., None] * top * ((i + 1) / n) ** p
        out = out * (1 - a) + 255 * a
    return _u8(out)


EFFECTS = {"shadow": ta_shadow, "rain": ta_rain, "flare": ta_flare}


def ta_damage(img, rng, kind=None, p_hard=0.25, p_two=0.25):
    """One damaged copy: 1 effect, or 2 with probability p_two."""
    names = [kind] if kind else list(rng.permutation(list(EFFECTS)))[:2 if rng.random() < p_two else 1]
    hard = bool(rng.random() < p_hard)
    for k in names:
        img = EFFECTS[k](img, rng, hard)
    return img
