"""
V7/V8 Preprocessing Module — Multi-View Gated Architecture
----------------------------------------------------------
Classical, deterministic 3-view preprocessing at canonical 48x48 resolution:
  * V_light: Impulse-clean + aspect-safe 48x48 + damped gray-world WB +
             p2-p98 stretch + adaptive dark-lift gamma BEFORE noise gating +
             post-stretch MAD noise-gated CLAHE, bilateral smoothing & unsharp.
  * V_flat:  Impulse-clean + two-scale log-Retinex illumination flattening + CLAHE.
  * V_gated: Chroma-ellipse rectification + MAD noise-gated denoising +
             spectral motion PSF Wiener deconvolution.
  * chroma_tight_crop: Gated HSV red/blue rim localization for far/bordered signs.
"""

import sys
import os
import cv2
import numpy as np

_proj_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _proj_root not in sys.path:
    sys.path.insert(0, _proj_root)

from src.v7.v7_modules import (
    estimate_noise_sigma,
    estimate_motion_psf,
    _line_psf,
    _gaussian_psf,
    wiener_deblur,
    ellipse_rectify,
    sharpness,
)
from src.v7.robust_io import square_pad_or_stretch


def _remove_impulse_spikes(bgr: np.ndarray, thresh: int = 45, min_noise: float = 6.0) -> np.ndarray:
    """
    Noise-gated impulse spike removal:
    Only triggers when MAD noise floor >= min_noise so ultra-sharp clean signs
    keep 100% crisp 1px digit edges while noisy/salt-and-pepper images are cleaned.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    if estimate_noise_sigma(gray) < min_noise:
        return bgr
    med = cv2.medianBlur(bgr, 3)
    diff = np.abs(bgr.astype(np.int16) - med.astype(np.int16)).max(axis=2)
    mask = diff > thresh
    if np.any(mask):
        return np.where(mask[..., None], med, bgr)
    return bgr


# ---------------------------------------------------------------------------
# View 1 — V_light: Calibrated Illumination & Noise-Safe Restoration
# ---------------------------------------------------------------------------

def view_light(bgr: np.ndarray) -> np.ndarray:
    """
    View 1: General-purpose restoration calibrated for dark, noisy, and cast signs.
    Receives an aspect-ratio-padded BGR image and returns a 48x48 BGR uint8 image.
    """
    clean_bgr = _remove_impulse_spikes(bgr, thresh=45)
    h, w = clean_bgr.shape[:2]
    interp = cv2.INTER_AREA if min(h, w) > 48 else cv2.INTER_CUBIC
    img = cv2.resize(clean_bgr, (48, 48), interpolation=interp)

    # Damped gray-world white balance (40% blend preserves blue/red sign saturation)
    b, g, r = cv2.split(img.astype(np.float32))
    mb, mg, mr = np.mean(b) + 1e-4, np.mean(g) + 1e-4, np.mean(r) + 1e-4
    m_avg = (mb + mg + mr) / 3.0
    alpha = 0.40
    wb = cv2.merge([
        np.clip(b * ((1.0 - alpha) + alpha * (m_avg / mb)), 0, 255),
        np.clip(g * ((1.0 - alpha) + alpha * (m_avg / mg)), 0, 255),
        np.clip(r * ((1.0 - alpha) + alpha * (m_avg / mr)), 0, 255),
    ]).astype(np.uint8)

    # LAB dynamic range stretch + adaptive dark-lift gamma BEFORE noise measurement
    lab = cv2.cvtColor(wb, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    p2, p98 = np.percentile(l_ch, (2, 98))
    if p98 - p2 > 4:
        l_ch = np.clip((l_ch.astype(np.float32) - p2) * 255.0 / (p98 - p2), 0, 255).astype(np.uint8)
    med_l = float(np.median(l_ch))
    if 2.0 < med_l < 100.0:
        gamma = np.clip(np.log(0.48) / np.log(med_l / 255.0), 0.45, 1.0)
        l_ch = np.clip(((l_ch.astype(np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)

    # Measure noise AFTER stretching so deep-night noise is properly detected
    noise_post = estimate_noise_sigma(l_ch)
    clip = 1.6 if noise_post > 14.0 else 2.2
    l_eq = cv2.createCLAHE(clipLimit=clip, tileGridSize=(6, 6)).apply(l_ch)
    out = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    # Noise-gated bilateral smoothing
    if noise_post > 14.0:
        out = cv2.bilateralFilter(out, d=5, sigmaColor=45, sigmaSpace=25)
    elif noise_post > 7.0:
        out = cv2.bilateralFilter(out, d=5, sigmaColor=30, sigmaSpace=20)
    else:
        out = cv2.bilateralFilter(out, d=5, sigmaColor=16, sigmaSpace=12)

    # Luminance unsharp mask only when post-stretch noise is low
    if noise_post < 12.0:
        lab2 = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l2, a2, b2 = cv2.split(lab2)
        blur_l = cv2.GaussianBlur(l2, (0, 0), 1.2)
        l2 = np.clip(cv2.addWeighted(l2, 1.25, blur_l, -0.25, 0), 0, 255).astype(np.uint8)
        out = cv2.cvtColor(cv2.merge([l2, a2, b2]), cv2.COLOR_LAB2BGR)

    return out


# ---------------------------------------------------------------------------
# View 2 — V_flat: Two-Scale Log-Retinex Illumination Flattening
# ---------------------------------------------------------------------------

def view_flat(bgr_48: np.ndarray) -> np.ndarray:
    """View 2: Illumination flattening via two-scale log Retinex (shadow/glare invariant)."""
    clean_48 = _remove_impulse_spikes(bgr_48, thresh=45)
    ycrcb = cv2.cvtColor(clean_48, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)

    yf = y.astype(np.float32) + 1.0
    r1 = np.log(yf) - np.log(cv2.GaussianBlur(yf, (0, 0), 5.0) + 1.0)
    r2 = np.log(yf) - np.log(cv2.GaussianBlur(yf, (0, 0), 14.0) + 1.0)
    refl = 0.45 * r1 + 0.55 * r2

    p1, p99 = np.percentile(refl, (1, 99))
    y_norm = np.clip((refl - p1) * 255.0 / (p99 - p1 + 1e-4), 0, 255).astype(np.uint8)
    y_flat = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6)).apply(y_norm)

    return cv2.cvtColor(cv2.merge([y_flat, cr, cb]), cv2.COLOR_YCrCb2BGR)


# ---------------------------------------------------------------------------
# View 3 — V_gated: Chroma Rectification + Wiener Deblur + Noise Gating
# ---------------------------------------------------------------------------

def view_gated(bgr_input: np.ndarray) -> np.ndarray:
    """View 3: Gated adaptive enhancement with rectification, deconvolution, and noise control."""
    h, w = bgr_input.shape[:2]
    work_img = cv2.resize(
        bgr_input, (96, 96),
        interpolation=cv2.INTER_CUBIC if w < 96 else cv2.INTER_AREA
    )

    rect, _ = ellipse_rectify(work_img)
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    sigma_noise = estimate_noise_sigma(gray)

    ycrcb = cv2.cvtColor(rect, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)

    p2, p98 = np.percentile(y, (2, 98))
    if p98 - p2 > 6:
        y = np.clip(
            (y.astype(np.float32) - p2) * 255.0 / (p98 - p2), 0, 255
        ).astype(np.uint8)

    y = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(6, 6)).apply(y)

    if sigma_noise > 22.0:
        y = cv2.fastNlMeansDenoising(y, h=10, templateWindowSize=5, searchWindowSize=13)
    elif sigma_noise > 8.0:
        y = cv2.bilateralFilter(y, d=5, sigmaColor=45, sigmaSpace=30)
    else:
        y = cv2.bilateralFilter(y, d=5, sigmaColor=25, sigmaSpace=25)

    psf_angle, psf_len, psf_conf = estimate_motion_psf(y)
    if psf_conf > 0.35 and sigma_noise < 16.0:
        psf_k = _line_psf(psf_len, psf_angle, 15)
        y = wiener_deblur(y, psf_k, K=0.03)
    elif sigma_noise < 12.0 and sharpness(y) < 350.0:
        # Isotropic lens/defocus blur Wiener deconvolution
        y = wiener_deblur(y, _gaussian_psf(sigma=1.4, size=11), K=0.05)
    else:
        blur = cv2.GaussianBlur(y, (0, 0), 1.5)
        y = np.clip(cv2.addWeighted(y, 1.35, blur, -0.35, 0), 0, 255).astype(np.uint8)

    enhanced_96 = cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2BGR)
    return cv2.resize(enhanced_96, (48, 48), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Gated Chroma Sign Tight-Crop (for black borders & far signs)
# ---------------------------------------------------------------------------

def chroma_tight_crop(bgr: np.ndarray):
    """
    Detect red/blue sign boundary via HSV thresholding + morphology.
    Returns (cropped_bgr, True) if a clean bounded sign occupying 16%-86% is found,
    otherwise (bgr, False).
    """
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = ((((hh <= 12) | (hh >= 165)) | ((hh >= 95) & (hh <= 135))) & (ss > 55) & (vv > 35)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return bgr, False
    pts = [c for c in cnts if cv2.contourArea(c) > 0.03 * h * w]
    if not pts:
        return bgr, False
    x, y, bw, bh = cv2.boundingRect(np.vstack(pts))
    area_ratio = (bw * bh) / float(h * w)
    ar = bw / max(bh, 1)
    if area_ratio < 0.16 or area_ratio > 0.86 or ar < 0.65 or ar > 1.55:
        return bgr, False
    pad_x = int(0.05 * bw)
    pad_y = int(0.05 * bh)
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(w, x + bw + pad_x)
    y1 = min(h, y + bh + pad_y)
    return bgr[y0:y1, x0:x1], True


# ---------------------------------------------------------------------------
# make_views — produces all 3 complementary views (each 48x48 BGR)
# ---------------------------------------------------------------------------

def make_views(bgr: np.ndarray) -> list:
    """Produce the 3 complementary preprocessing views (each 48x48 BGR)."""
    if bgr is None or bgr.size == 0:
        raise ValueError("Invalid image")

    padded = square_pad_or_stretch(bgr)
    ph, pw = padded.shape[:2]
    interp = cv2.INTER_AREA if min(ph, pw) > 48 else cv2.INTER_CUBIC
    bgr_canonical = cv2.resize(padded, (48, 48), interpolation=interp)

    v1 = view_light(padded)
    v2 = view_flat(bgr_canonical)
    v3 = view_gated(bgr)
    return [v1, v2, v3]


def preprocess_image_v7(bgr: np.ndarray) -> np.ndarray:
    """Single-image entry point returning the primary view (48x48 BGR)."""
    return make_views(bgr)[0]
