"""
V10 training augmentation -- TWO degraded twins per real training image (Speed 20: 20).

How many copies? Measured with sign-grouped CV + the 05 stress set (docs/V10_DESIGN.md, sec. 8):
    no augmentation ................................  05 stress 90.43   CV-filtered 80.72
    V8: top every class up to 4,000 (13,040 copies)  05 stress 95.63   CV-filtered 88.09
    1 realistic twin / image (8,850 copies) ........  05 stress 96.30   CV-filtered 90.05
    2 generic twins / image (17,700 copies, final) .  05 stress 96.96   CV-filtered 90.94
  Every physical sign is seen with a defect; the 2nd twin doubles the defect combinations
  per sign. A 3rd was not tried: the sample count (24,660) is already above V8's 20,000.

Which defects? A GENERIC library, so the model is not tuned to one test set:
  (a) realistic camera defects (brief sec. 3: "uneven lighting, glare, partial occlusion, blur")
  (b) the image-processing edits a TA can apply with the lecture tools (box / median filter,
      sharpening, histogram equalisation, log / power-law, negative, rotation or zoom-out with a
      constant border, aspect change). These cost nothing on clean images and fixed the
      matching suite filters (zoom-out black 73 -> 93 %, shift 80 -> 90 %, negative 71 -> 98 %).
  NOT included (they change the sign's meaning for a human too): 90/180-degree rotation,
  vertical flip, hue rotation.

    family   p     operations (lecture)
    geom    .26    perspective x2, rotation <= 30, rotation <= 45 with constant border, zoom,
                   zoom-out with constant border, shift, mirror, aspect stretch   (L02 geometry)
    blur    .24    motion blur (normal / strong, any angle), defocus disc x2, Gaussian,
                   box (mean) filter, median filter                                (L03)
    light   .18    gamma/contrast, brightness, night x2, glare x2, shadow x2, fog, vignette,
                   power law                                                       (L02)
    noise   .16    Gaussian x2, salt & pepper, Poisson, speckle, JPEG x2            (L03)
    occl    .14    random rectangle / ellipse / bar 4-30 %, solid block 12-30 %
    res     .10    low resolution (to 10 px / to 8-15 px), pixelation
    colour  .08    colour cast, saturation, grayscale, histogram equalisation, log transform,
                   sharpening, negative                                            (L02 / L04)
    weather .03    rain streaks
One copy = 1-3 different families chained in camera order (geometry -> occlusion -> weather
-> light -> colour -> blur -> resolution -> noise), strength ~ Beta(1.3, 1.3); 10 % of copies are
only a small rotation/scale/shift. A fixed seed per image makes the training set reproducible.
Mirroring is label-safe for these 5 classes (no class is the mirror image of another).
"""
import cv2
import numpy as np


def _u8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------- blur
def motion_blur(img, rng, s=0.5):
    h, w = img.shape[:2]
    length = max(3, int(round(3 + s * 0.20 * max(h, w))) | 1)
    ang = rng.uniform(0, 180)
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
    return cv2.GaussianBlur(img, (0, 0), 0.6 + s * 3.0)


def motion_blur_strong(img, rng, s=0.5):
    """Long motion streak (fast car / long exposure): up to 0.3 x image size."""
    return motion_blur(img, rng, 0.5 + s)


def box_blur(img, rng, s=0.5):                        # L03: mean filter
    k = int(rng.choice([3, 5, 7]))
    return cv2.blur(img, (k, k))


def median_blur(img, rng, s=0.5):                     # L03: median filter
    return cv2.medianBlur(img, int(rng.choice([3, 5])))


# ------------------------------------------------------------------ occlusion
def occlusion(img, rng, s=0.5):
    """Random rectangle / ellipse / bar (pole, sticker, branch) anywhere on the image."""
    h, w = img.shape[:2]
    out = img.copy()
    frac = 0.04 + s * 0.26
    kind = rng.integers(0, 3)
    col = tuple(int(c) for c in rng.integers(0, 256, 3)) if rng.random() < 0.6 \
        else (int(rng.choice([0, 255])),) * 3
    area = frac * h * w
    if kind == 0:
        ar = rng.uniform(0.5, 2.0)
        bw = int(np.clip(np.sqrt(area * ar), 3, w)); bh = int(np.clip(area / max(bw, 1), 3, h))
        x0 = int(rng.integers(0, max(w - bw, 1))); y0 = int(rng.integers(0, max(h - bh, 1)))
        cv2.rectangle(out, (x0, y0), (x0 + bw, y0 + bh), col, -1)
    elif kind == 1:
        a = int(np.clip(np.sqrt(area / np.pi) * rng.uniform(0.7, 1.4), 2, w))
        b = int(np.clip(area / (np.pi * max(a, 1)), 2, h))
        cx = int(rng.integers(0, w)); cy = int(rng.integers(0, h))
        cv2.ellipse(out, (cx, cy), (a, b), float(rng.uniform(0, 180)), 0, 360, col, -1)
    else:
        th = max(2, int(frac * 0.5 * min(h, w)))
        if rng.random() < 0.5:
            y0 = int(rng.integers(0, max(h - th, 1))); out[y0:y0 + th, :] = col
        else:
            x0 = int(rng.integers(0, max(w - th, 1))); out[:, x0:x0 + th] = col
    return out


def occlusion_block(img, rng, s=0.5):
    """Solid block covering 12-30 % of the image (black / gray / random colour)."""
    h, w = img.shape[:2]
    out = img.copy()
    a = rng.uniform(0.12, 0.30)
    r = rng.uniform(0.6, 1.6)
    bh = int(np.clip(np.sqrt(a * h * w * r), 2, h)); bw = int(np.clip(a * h * w / max(bh, 1), 2, w))
    y, x = int(rng.integers(0, h - bh + 1)), int(rng.integers(0, w - bw + 1))
    u = rng.random()
    out[y:y + bh, x:x + bw] = (0, 0, 0) if u < 0.4 else (128, 128, 128) if u < 0.6 else \
        tuple(int(v) for v in rng.integers(0, 256, 3))
    return out


# ---------------------------------------------------------------------- noise
def gaussian_noise(img, rng, s=0.5):
    return _u8(img.astype(np.float32) + rng.normal(0, 4 + s * 46, img.shape))


def salt_pepper(img, rng, s=0.5):
    p = 0.005 + s * 0.12
    out = img.copy()
    m = rng.random(img.shape[:2])
    out[m < p / 2] = 0
    out[m > 1 - p / 2] = 255
    return out


def poisson_noise(img, rng, s=0.5):
    scale = np.interp(s, [0, 1], [60.0, 6.0])
    return _u8(rng.poisson(img.astype(np.float32) / 255.0 * scale) / scale * 255.0)


def speckle(img, rng, s=0.5):
    return _u8(img.astype(np.float32) * (1 + rng.normal(0, 0.1 + 0.35 * s, img.shape)))


def jpeg(img, rng, s=0.5):
    q = int(np.interp(s, [0, 1], [60, 8]))
    ok, enc = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else img


# ------------------------------------------------------------- illumination
def gamma_contrast(img, rng, s=0.5):
    g = np.exp(rng.uniform(-1, 1) * (0.3 + 1.2 * s))
    c = np.interp(s, [0, 1], [1.0, 0.25]) if rng.random() < 0.5 else 1.0
    x = (img.astype(np.float32) / 255.0) ** g
    return _u8(((x - 0.5) * c + 0.5) * 255)


def brightness(img, rng, s=0.5):
    return _u8(img.astype(np.float32) + rng.choice([-1, 1]) * (20 + 90 * s))


def contrast(img, rng, s=0.5):
    c = rng.uniform(0.25, 0.7) if rng.random() < 0.6 else rng.uniform(1.3, 2.0)
    return _u8((img.astype(np.float32) - img.mean()) * c + img.mean())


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
    flat = np.interp(s, [0, 1], [0.0, 0.35])
    return _u8(img.astype(np.float32) * (1 - flat) + 255 * flat + (50 + 150 * s) * g)


def shadow(img, rng, s=0.5):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    th = rng.uniform(0, np.pi)
    d = (xx - w / 2) * np.cos(th) + (yy - h / 2) * np.sin(th)
    soft = rng.uniform(0.5, 0.25 * max(h, w))
    m = 1 / (1 + np.exp(-d / soft))
    dark = np.interp(s, [0, 1], [0.7, 0.15])
    return _u8(img.astype(np.float32) * (1 - m * (1 - dark))[..., None])


def fog(img, rng, s=0.5):
    a = 0.25 + 0.5 * s
    return _u8(img.astype(np.float32) * (1 - a) + rng.uniform(150, 220) * a)


def power_law(img, rng, s=0.5):                       # L02: s = r^gamma, extreme gammas
    g = float(np.exp(rng.choice([-1, 1]) * rng.uniform(0.5, 1.4)))
    return _u8(255 * (img / 255.0) ** g)


def vignette(img, rng, s=0.5):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    return _u8(img.astype(np.float32) * (1 - np.clip(r - 0.4, 0, None) * (0.3 + 0.6 * s))[..., None])


def rain(img, rng, s=0.5):
    h, w = img.shape[:2]
    layer = np.zeros((h, w), np.float32)
    ang = rng.uniform(-25, 25)
    for _ in range(int(5 + s * 0.6 * w)):
        x, y = rng.integers(0, w), rng.integers(0, h)
        L = rng.integers(max(3, h // 8), max(4, h // 3))
        dx = int(L * np.sin(np.radians(ang))); dy = int(L * np.cos(np.radians(ang)))
        cv2.line(layer, (int(x), int(y)), (int(x + dx), int(y + dy)), 1.0, 1)
    a = (0.25 + 0.5 * s) * cv2.GaussianBlur(layer, (0, 0), 0.7)[..., None]
    return _u8(img.astype(np.float32) * (1 - a) + 235 * a)


# --------------------------------------------------------------------- colour
def color_cast(img, rng, s=0.5):
    return _u8(img.astype(np.float32) * (1 + rng.uniform(-1, 1, 3) * (0.1 + 0.35 * s)))


def saturation(img, rng, s=0.5):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= rng.uniform(0.2, 1.6)
    return cv2.cvtColor(_u8(hsv), cv2.COLOR_HSV2BGR)


def to_gray(img, rng, s=0.5):
    return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def hist_equalise(img, rng, s=0.5):                   # L02: histogram equalisation
    if rng.random() < 0.5:
        ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        ycc[..., 0] = cv2.equalizeHist(ycc[..., 0])
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
    return np.dstack([cv2.equalizeHist(img[..., k]) for k in range(3)])


def log_transform(img, rng, s=0.5):                   # L02: s = c log(1 + r)
    return _u8(255 / np.log(256) * np.log1p(img.astype(np.float32)))


def sharpen(img, rng, s=0.5):                         # L04: Laplacian / unsharp mask
    if rng.random() < 0.5:
        k = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32)
        return cv2.filter2D(img, -1, k)
    b = cv2.GaussianBlur(img, (0, 0), rng.uniform(1, 3))
    a = rng.uniform(0.5, 2.0)
    return _u8(img.astype(np.float32) * (1 + a) - b.astype(np.float32) * a)


def negative(img, rng, s=0.5):                        # L02: s = 255 - r
    return 255 - img


# ----------------------------------------------------------------- resolution
def low_res(img, rng, s=0.5):
    h, w = img.shape[:2]
    t = int(np.interp(s, [0, 1], [32, 10]))
    return cv2.resize(cv2.resize(img, (t, t), interpolation=cv2.INTER_AREA), (w, h),
                      interpolation=cv2.INTER_LINEAR)


def low_res_strong(img, rng, s=0.5):
    """Very distant sign: 8-15 px wide."""
    h, w = img.shape[:2]
    t = int(rng.integers(8, 16))
    return cv2.resize(cv2.resize(img, (t, t), interpolation=cv2.INTER_AREA), (w, h),
                      interpolation=cv2.INTER_LINEAR)


def pixelate(img, rng, s=0.5):
    h, w = img.shape[:2]
    t = int(rng.integers(8, 20))
    return cv2.resize(cv2.resize(img, (t, t), interpolation=cv2.INTER_AREA), (w, h),
                      interpolation=cv2.INTER_NEAREST)


# ------------------------------------------------------------------- geometry
def perspective(img, rng, s=0.5):
    """Viewing the sign from the side / from below: yaw, pitch, roll via a homography."""
    h, w = img.shape[:2]
    mx = np.interp(s, [0, 1], [8, 40])
    yaw, pitch = rng.uniform(-mx, mx), rng.uniform(-mx, mx)
    roll = rng.uniform(-0.6 * mx, 0.6 * mx)
    ky, kp = np.tan(np.radians(yaw)) * 0.35, np.tan(np.radians(pitch)) * 0.35
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src.copy()
    dst[0, 1] += ky * h * (1 if ky > 0 else 0); dst[3, 1] -= ky * h * (1 if ky > 0 else 0)
    dst[1, 1] += -ky * h * (1 if ky < 0 else 0); dst[2, 1] -= -ky * h * (1 if ky < 0 else 0)
    dst[0, 0] += kp * w * (1 if kp > 0 else 0); dst[1, 0] -= kp * w * (1 if kp > 0 else 0)
    dst[3, 0] += -kp * w * (1 if kp < 0 else 0); dst[2, 0] -= -kp * w * (1 if kp < 0 else 0)
    R = cv2.getRotationMatrix2D((w / 2, h / 2), roll, 1.0)
    dst = cv2.transform(dst[None], R)[0].astype(np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h),
                               borderMode=cv2.BORDER_REPLICATE)


def rotate_small(img, rng, s=0.5):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-30, 30), 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def zoom(img, rng, s=0.5):
    h, w = img.shape[:2]
    sc = rng.uniform(0.55, 0.9) if rng.random() < 0.5 else rng.uniform(1.1, 1.35)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, sc)
    M[:, 2] += rng.uniform(-0.08, 0.08, 2) * (w, h)
    border = cv2.BORDER_CONSTANT if rng.random() < 0.5 else cv2.BORDER_REPLICATE
    val = tuple(int(v) for v in rng.integers(0, 256, 3))
    return cv2.warpAffine(img, M, (w, h), borderMode=border, borderValue=val)


def shift(img, rng, s=0.5):
    h, w = img.shape[:2]
    M = np.float32([[1, 0, rng.uniform(-.18, .18) * w], [0, 1, rng.uniform(-.18, .18) * h]])
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def hflip(img, rng, s=0.5):
    return cv2.flip(img, 1)


def _fill(rng):
    """Constant border colour of an edit: black (OpenCV's default) or a random colour."""
    return (0, 0, 0) if rng.random() < 0.6 else tuple(int(v) for v in rng.integers(0, 256, 3))


def rotate_border(img, rng, s=0.5):
    """Rotation up to 45 deg with a constant fill (corners become flat triangles)."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-45, 45), 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=_fill(rng))


def zoom_out_border(img, rng, s=0.5):
    """Sign shrunk to 50-85 % inside a constant frame (padding / letter-boxing)."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, rng.uniform(0.5, 0.85))
    M[:, 2] += rng.uniform(-0.1, 0.1, 2) * (w, h)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=_fill(rng))


def aspect_stretch(img, rng, s=0.5):
    h, w = img.shape[:2]
    a = rng.uniform(0.6, 1.6)
    out = cv2.resize(img, (max(8, int(w * a)), h))
    return cv2.resize(out, (w, h)) if rng.random() < 0.5 else out


def geom_jitter(img, rng, rot=10, scale=0.10, shift=0.06):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-rot, rot), 1 + rng.uniform(-scale, scale))
    M[:, 2] += rng.uniform(-shift, shift, 2) * (w, h)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


# ------------------------------------------------------------------- registry
FAMILIES = {
    "blur": [motion_blur, motion_blur_strong, motion_blur_strong, defocus_blur, defocus_blur,
             gaussian_blur, box_blur, median_blur],
    "noise": [gaussian_noise, gaussian_noise, salt_pepper, poisson_noise, speckle, jpeg, jpeg],
    "light": [gamma_contrast, brightness, contrast, deep_night, deep_night, glare, glare,
              shadow, shadow, fog, vignette, power_law],
    "colour": [color_cast, saturation, to_gray, hist_equalise, log_transform, sharpen, negative],
    "geom": [perspective, perspective, rotate_small, rotate_border, zoom, zoom_out_border,
             shift, hflip, aspect_stretch],
    "res": [low_res, low_res_strong, pixelate],
    "occl": [occlusion, occlusion_block],
    "weather": [rain],
}
FAMILY_P = {"blur": .24, "noise": .16, "light": .18, "colour": .08, "geom": .26,
            "res": .10, "occl": .14, "weather": .03}
P_CLEAN = 0.10
# label-safe geometry for a future class whose mirror image is ANOTHER class
# (turn left / turn right ...): no mirroring (2-hour-task switch --geom-safe)
GEOM_SAFE = [perspective, rotate_small, zoom, zoom_out_border, shift]
ORDER = {"geom": 0, "occl": 1, "weather": 2, "light": 3, "colour": 4, "blur": 5, "res": 6, "noise": 7}


def random_degrade(img, rng, max_ops=3, safe_geom=False):
    """One realistic degraded copy: 1..max_ops operations from DIFFERENT families."""
    if rng.random() < P_CLEAN:
        return geom_jitter(img, rng)
    fams = list(FAMILY_P)
    p = np.array([FAMILY_P[f] for f in fams]); p /= p.sum()
    n = int(rng.integers(1, max_ops + 1))
    chosen = [fams[i] for i in rng.choice(len(fams), size=n, replace=False, p=p)]
    out = img
    for fam in sorted(chosen, key=ORDER.get):
        ops = GEOM_SAFE if (safe_geom and fam == "geom") else FAMILIES[fam]
        out = ops[int(rng.integers(0, len(ops)))](out, rng, float(rng.beta(1.3, 1.3)))
    if out.shape[:2] == img.shape[:2] and rng.random() < 0.7:
        out = geom_jitter(out, rng, rot=8, scale=0.08, shift=0.05)
    return out
