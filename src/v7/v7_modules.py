"""
v7_modules.py -- drop-in classical building blocks for V7 (numpy + OpenCV only).

 estimate_noise_sigma   MAD-of-wavelet-like noise estimate (robust vs. V6's raw HF threshold)
 estimate_motion_psf    blur direction/length from directional gradient energy
 wiener_deblur          regularised Wiener deconvolution with estimated line PSF
 lpq_hist               Local Phase Quantisation (blur-insensitive texture, replaces fragile LBP)
 core_color_feats       red/black/white/blue fractions in the CORE + left/right halves
 ellipse_rectify        GATED perspective rectification from the red/blue rim (not from Otsu luminance)
 tta_views              small rotation/scale/shift views for test-time averaging
 em_prior_adapt         Saerens-style label-shift correction of posteriors on the hidden batch
All functions are deterministic.
"""
import cv2
import numpy as np


# ------------------------------------------------------------------ noise
def estimate_noise_sigma(gray):
    """Robust sigma: MAD of the noise-only Laplacian-like mask response (edges are outliers -> ignored).
    mask [[1,-2,1],[-2,4,-2],[1,-2,1]] has L2 gain 6  ->  sigma = MAD/0.6745/6."""
    g = gray.astype(np.float32)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = cv2.filter2D(g, -1, k)[1:-1, 1:-1]
    return float(np.median(np.abs(r - np.median(r))) / 0.6745 / 6.0)


# ------------------------------------------------------------------- blur
def estimate_motion_psf(gray, n_angles=12):
    """Return (angle_deg, length_px, confidence).  Motion blur lowers gradient energy ALONG the
    blur direction, so the direction of minimum directional-derivative energy ~ blur direction."""
    g = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    g = (g * np.hanning(64)[:, None] * np.hanning(64)[None, :]).astype(np.float32)   # kill border edges
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    angs = np.arange(n_angles) * 180.0 / n_angles
    e = np.array([np.mean((gx * np.cos(np.radians(a)) + gy * np.sin(np.radians(a))) ** 2) for a in angs])
    e = e + 1e-6
    a_min = angs[int(np.argmin(e))]
    ratio = float(e.min() / e.max())                    # 1 = isotropic (no motion), ->0 = strong motion
    conf = float(np.clip(1.0 - ratio / 0.6, 0, 1))
    length = float(np.clip(3 + 12 * conf, 3, 15))
    return a_min, length, conf


def _line_psf(length, angle_deg, size):
    L = max(3, int(round(length)) | 1)
    k = np.zeros((size, size), np.float32)
    c = size // 2
    dx, dy = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    cv2.line(k, (int(round(c - dx * (L // 2))), int(round(c - dy * (L // 2)))),
             (int(round(c + dx * (L // 2))), int(round(c + dy * (L // 2)))), 1.0, 1)
    return k / max(k.sum(), 1e-6)


def _gaussian_psf(sigma=1.4, size=11):
    ax = np.arange(-(size // 2), size // 2 + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return (k / max(k.sum(), 1e-6)).astype(np.float32)


def wiener_deblur(gray, psf, K=0.02):
    """K = noise-to-signal power; raise (0.05-0.1) when estimate_noise_sigma is high."""
    g = gray.astype(np.float32) / 255.0
    pad = 8
    gp = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    H = np.fft.fft2(_centre_pad(psf, gp.shape))
    G = np.fft.fft2(gp)
    F = np.conj(H) / (np.abs(H) ** 2 + K) * G
    f = np.real(np.fft.ifft2(F))[pad:-pad, pad:-pad]
    return np.clip(f * 255.0, 0, 255).astype(np.uint8)


def _centre_pad(psf, shape):
    out = np.zeros(shape, np.float32)
    h, w = psf.shape
    out[:h, :w] = psf
    return np.roll(out, (-(h // 2), -(w // 2)), axis=(0, 1))


def sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# -------------------------------------------------------------------- LPQ
def lpq_hist(gray, win=5):
    """Blur-insensitive texture descriptor (Ojansivu & Heikkila). 256-bin -> returns 64-bin
    pooled (4 quadrants x 16) to keep dims small.  Quantises phase of 4 low frequencies."""
    g = gray.astype(np.float32)
    r = (win - 1) // 2
    x = np.arange(-r, r + 1, dtype=np.float32)
    w0 = np.ones_like(x); w1 = np.exp(-2j * np.pi * x * (1.0 / win))
    def conv(row, col):
        k = np.outer(col, row)
        return cv2.filter2D(g, -1, np.real(k).astype(np.float32), borderType=cv2.BORDER_REFLECT) + \
            1j * cv2.filter2D(g, -1, np.imag(k).astype(np.float32), borderType=cv2.BORDER_REFLECT)
    f1 = conv(w1, w0); f2 = conv(w0, w1); f3 = conv(w1, w1); f4 = conv(w1, np.conj(w1))
    code = np.zeros(g.shape, np.int32)
    for i, f in enumerate([f1, f2, f3, f4]):
        code += ((np.real(f) > 0).astype(np.int32) << (2 * i)) + ((np.imag(f) > 0).astype(np.int32) << (2 * i + 1))
    h, w = g.shape; feats = []
    for ys in (slice(0, h // 2), slice(h // 2, h)):
        for xs in (slice(0, w // 2), slice(w // 2, w)):
            hist, _ = np.histogram(code[ys, xs] >> 4, bins=16, range=(0, 16), density=True)
            feats.append(hist)
    return np.concatenate(feats).astype(np.float32)


# ------------------------------------------------------------ colour core
def core_color_feats(bgr48):
    """The brief's sample for class 2 shows a RED truck + BLACK car in the core while 0/1 have BLACK
    digits only -> core red fraction is a near-perfect 1-vs-2 cue and survives blur/fog better than HOG.
    (Verify on real images.)  Returns 15 dims."""
    hsv = cv2.cvtColor(bgr48, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    red = ((h <= 10) | (h >= 168)) & (s > 70) & (v > 50)
    blue = (h >= 98) & (h <= 135) & (s > 70) & (v > 40)
    black = v < 70
    white = (s < 50) & (v > 150)
    out = []
    for m in (red, blue, black, white):
        core = m[12:36, 12:36]
        out += [core.mean(), core[:, :12].mean(), core[:, 12:].mean()]
    out += [red[12:36, :12].mean() - red[12:36, 12:].mean(),        # truck(red) left vs car right
            black[12:36, :12].mean() - black[12:36, 12:].mean(),
            (red[12:36, 12:36].sum() + 1) / (black[12:36, 12:36].sum() + red[12:36, 12:36].sum() + 2)]
    return np.array(out, np.float32)


# ------------------------------------------------------- gated rectification
def ellipse_rectify(bgr, ecc_thresh=1.30, min_fit=0.80):
    """Rectify ONLY when a red/blue rim ellipse is fitted reliably.  Returns (img, applied).
    Luminance-Otsu contours (V6) mis-fire on shadows/fog/glare -> use chroma mask instead."""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = (((hsv[..., 0] <= 10) | (hsv[..., 0] >= 168) | ((hsv[..., 0] >= 98) & (hsv[..., 0] <= 135)))
         & (hsv[..., 1] > 70) & (hsv[..., 2] > 40)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return bgr, False
    c = max(cnts, key=cv2.contourArea)
    if len(c) < 20 or cv2.contourArea(c) < 0.10 * h * w:
        return bgr, False
    (cx, cy), (MA, ma), ang = cv2.fitEllipse(c)
    a, b = max(MA, ma), min(MA, ma)
    ecc = a / max(b, 1e-3)
    # goodness of fit: filled-ellipse IoU with the contour region
    e = np.zeros((h, w), np.uint8); cv2.ellipse(e, ((cx, cy), (MA, ma), ang), 255, -1)
    f = np.zeros((h, w), np.uint8); cv2.drawContours(f, [c], -1, 255, -1)
    iou = (np.logical_and(e, f).sum() + 1) / (np.logical_or(e, f).sum() + 1)
    if ecc < ecc_thresh or ecc > 2.2 or iou < min_fit:
        return bgr, False
    # scale along the minor axis direction so ellipse -> circle, keep area
    th = np.radians(ang if MA < ma else ang + 90.0)     # minor-axis direction in image coords
    s = a / b
    T = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], np.float32)
    R = np.array([[np.cos(th), np.sin(th), 0], [-np.sin(th), np.cos(th), 0], [0, 0, 1]], np.float32)
    S = np.array([[s, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    M = np.linalg.inv(T) @ R.T @ S @ R @ T
    S2 = np.array([[1 / np.sqrt(s), 0, 0], [0, 1 / np.sqrt(s), 0], [0, 0, 1]], np.float32)
    M = np.linalg.inv(T) @ S2 @ T @ M
    return cv2.warpAffine(bgr, M[:2], (w, h), borderMode=cv2.BORDER_REPLICATE), True


# ----------------------------------------------------------------------- TTA
def tta_views(bgr48, rots=(-6, 0, 6), scales=(0.93, 1.0, 1.07), shifts=((0, 0), (2, 0), (-2, 0), (0, 2), (0, -2))):
    """Return a small deterministic list of geometric variants (~9)."""
    h, w = bgr48.shape[:2]
    out = [bgr48]
    for r in rots:
        for s in scales:
            if r == 0 and s == 1.0:
                continue
            M = cv2.getRotationMatrix2D((w / 2, h / 2), r, s)
            out.append(cv2.warpAffine(bgr48, M, (w, h), borderMode=cv2.BORDER_REPLICATE))
    for dx, dy in shifts[1:]:
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        out.append(cv2.warpAffine(bgr48, M, (w, h), borderMode=cv2.BORDER_REPLICATE))
    return out


# ------------------------------------------------------- label-shift (priors)
def em_prior_adapt(P, train_prior, iters=50, damp=0.5, min_n=200, max_ratio=4.0):
    """Saerens et al. 2002.  P: (N,K) CALIBRATED posteriors on the hidden batch.
    Only applied when N>=min_n.  damp<1 shrinks the correction (safety).  Returns adapted P."""
    P = np.asarray(P, np.float64); tp = np.asarray(train_prior, np.float64)
    if len(P) < min_n:
        return P
    q = tp.copy()
    for _ in range(iters):
        A = P * (q / tp); A /= A.sum(1, keepdims=True)
        q = A.mean(0)
    ratio = np.clip(q / tp, 1 / max_ratio, max_ratio) ** damp
    A = P * ratio; return A / A.sum(1, keepdims=True)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    # synthetic sign
    img = np.full((48, 48, 3), 235, np.uint8)
    cv2.circle(img, (24, 24), 21, (30, 30, 210), 5)
    cv2.putText(img, "20", (9, 31), cv2.FONT_HERSHEY_SIMPLEX, .62, (10, 10, 10), 2)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # noise
    assert estimate_noise_sigma(gray) < 3
    noisy = np.clip(gray + rng.normal(0, 15, gray.shape), 0, 255).astype(np.uint8)
    assert 10 < estimate_noise_sigma(noisy) < 30 and estimate_noise_sigma(noisy) > 4 * estimate_noise_sigma(gray)
    # motion blur direction + deblur improves sharpness
    L, ang = 9, 0.0
    k = _line_psf(L, ang, 15)
    blurred = cv2.filter2D(gray, -1, k, borderType=cv2.BORDER_REFLECT)
    a, ln, cf = estimate_motion_psf(blurred)
    print("PSF est: angle=%.0f len=%.1f conf=%.2f (truth angle 0)" % (a, ln, cf))
    assert min(a, 180 - a) <= 20 and cf > 0.2
    k_est = _line_psf(ln, a, 15)
    rest = wiener_deblur(blurred, k_est, K=0.02)
    print("sharpness blurred=%.0f restored=%.0f original=%.0f" % (sharpness(blurred), sharpness(rest), sharpness(gray)))
    assert sharpness(rest) > sharpness(blurred)
    # isotropic image -> low confidence (no hallucinated deblur)
    _, _, cf0 = estimate_motion_psf(gray)
    print("conf on sharp image:", round(cf0, 2))
    # LPQ blur insensitivity: distance(blur) should be << distance(different sign)
    other = img.copy(); cv2.putText(other, "30", (9, 31), cv2.FONT_HERSHEY_SIMPLEX, .62, (10, 10, 10), 2)
    other[:] = np.where(other == 235, 235, other)
    gb = cv2.GaussianBlur(gray, (0, 0), 1.2)
    d_blur = np.abs(lpq_hist(gray) - lpq_hist(gb)).sum()
    print("LPQ dims", lpq_hist(gray).shape, "L1(blur)=%.3f" % d_blur)
    # core colour feats
    assert core_color_feats(img).shape == (15,)
    # rectify: squash a circle sign horizontally -> should be re-circularised
    sq = cv2.resize(img, (30, 48)); sq = cv2.resize(sq, (48, 48))
    big = cv2.resize(img, (96, 96)); sq = cv2.warpAffine(big, np.float32([[0.65, 0, 17], [0, 1, 0]]), (96, 96),
                                                         borderMode=cv2.BORDER_CONSTANT, borderValue=(235, 235, 235))
    out, applied = ellipse_rectify(sq)
    print("rectify applied on squashed:", applied)
    out2, applied2 = ellipse_rectify(big); print("rectify applied on round sign (must be False):", applied2)
    assert applied and not applied2
    assert len(tta_views(img)) >= 12
    # EM prior adapt: balanced truth, skewed train prior
    K = 5; tp = np.array([.03, .32, .29, .19, .17])
    y = rng.integers(0, K, 1000)
    P = np.full((1000, K), 0.05); P[np.arange(1000), y] = 0.8; P = P * tp; P /= P.sum(1, keepdims=True)
    A = em_prior_adapt(P, tp, damp=1.0)
    print("acc before/after prior-adapt:", (P.argmax(1) == y).mean(), (A.argmax(1) == y).mean())
    print("v7_modules OK")
