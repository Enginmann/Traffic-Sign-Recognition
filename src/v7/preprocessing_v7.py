"""
V7 Preprocessing Module — Multi-View Gated Architecture (Calibrated & Enhanced)
-------------------------------------------------------------------------------
Implements Phase C of V7 Strategy with calibrated restoration:
- Resolution rule: canonical 48x48 working resolution for feature extractors.
- Non-square rule: pad with background instead of stretching if aspect ratio != 1:1.
- Multi-view generation:
    * V_light: Calibrated restoration pipeline:
               Gray-world white balance -> LAB percentile stretch -> adaptive CLAHE ->
               noise-gated bilateral -> streak suppression -> luminance unsharp.
               (Digit-safe, halo-free, color-stabilized).
    * V_flat:  Retinex illumination flattening (shadow/glare invariant).
    * V_gated: Gated adaptive V6 chain (rectify + noise + Wiener deblur).
"""

import sys
import os
import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Resolve the path to pre/pipeline.py from any working directory
# ---------------------------------------------------------------------------
_proj_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _proj_root not in sys.path:
    sys.path.insert(0, _proj_root)

from pre.pipeline import (
    apply_combined_restoration,
    gray_world_white_balance,
)
from src.v7.v7_modules import (
    estimate_noise_sigma,
    estimate_motion_psf,
    _line_psf,
    wiener_deblur,
    ellipse_rectify,
)
from src.v7.robust_io import square_pad_or_stretch


# ---------------------------------------------------------------------------
# View 1 — V_light: Calibrated Restoration Pipeline
# ---------------------------------------------------------------------------

def view_light(bgr: np.ndarray) -> np.ndarray:
    """
    View 1: Calibrated general-purpose image restoration.

    Receives the aspect-ratio-padded BGR image.
    Resizes canonically to 48x48 and applies:
      1. Gray-World white balancing (color constancy).
      2. Dynamic range percentile stretch (p2-p98).
      3. Adaptive LAB CLAHE (contrast enhancement without hue distortion).
      4. Noise-gated bilateral smoothing (preserves 1-2px stroke junctions).
      5. Selective white spike removal.
      6. Luminance-only gentle unsharp masking (halo & fringing free).

    Returns:
        48x48 BGR uint8 image.
    """
    h, w = bgr.shape[:2]
    interp = cv2.INTER_AREA if min(h, w) > 48 else cv2.INTER_CUBIC
    bgr_48 = cv2.resize(bgr, (48, 48), interpolation=interp)

    restored_48 = apply_combined_restoration(bgr_48, enable_inpaint=False)
    return restored_48


# ---------------------------------------------------------------------------
# View 2 — V_flat: Retinex illumination flattening (unchanged)
# ---------------------------------------------------------------------------

def view_flat(bgr_48: np.ndarray) -> np.ndarray:
    """View 2: Illumination flattening via single-scale Retinex (shadow/glare invariant)."""
    ycrcb = cv2.cvtColor(bgr_48, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)

    y_f = y.astype(np.float32) + 1.0
    illum = cv2.GaussianBlur(y_f, (0, 0), sigmaX=0.25 * 48) + 1e-4
    refl = y_f / illum

    # Rescale reflectance to [0, 255]
    p1, p99 = np.percentile(refl, (1, 99))
    refl_norm = np.clip((refl - p1) * 255.0 / (p99 - p1 + 1e-4), 0, 255).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(6, 6))
    y_flat = clahe.apply(refl_norm)

    return cv2.cvtColor(cv2.merge([y_flat, cr, cb]), cv2.COLOR_YCrCb2BGR)


# ---------------------------------------------------------------------------
# View 3 — V_gated: Wiener deblur + noise gating (unchanged)
# ---------------------------------------------------------------------------

def view_gated(bgr_input: np.ndarray) -> np.ndarray:
    """View 3: Gated adaptive enhancement with deconvolution and noise control."""
    h, w = bgr_input.shape[:2]
    work_img = cv2.resize(
        bgr_input, (96, 96),
        interpolation=cv2.INTER_CUBIC if w < 96 else cv2.INTER_AREA
    )

    # 1. Gated Chroma Ellipse Rectification
    rect, _ = ellipse_rectify(work_img)

    # 2. Measure Noise Floor on raw Y before stretching
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    sigma_noise = estimate_noise_sigma(gray)

    # 3. YCrCb Decoupling & Stretch
    ycrcb = cv2.cvtColor(rect, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)

    p2, p98 = np.percentile(y, (2, 98))
    if p98 - p2 > 6:
        y = np.clip(
            (y.astype(np.float32) - p2) * 255.0 / (p98 - p2), 0, 255
        ).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(6, 6))
    y = clahe.apply(y)

    # 4. Gated Denoising
    if sigma_noise > 22.0:
        y = cv2.fastNlMeansDenoising(y, h=10, templateWindowSize=5, searchWindowSize=13)
    elif sigma_noise > 8.0:
        y = cv2.bilateralFilter(y, d=5, sigmaColor=45, sigmaSpace=30)
    else:
        y = cv2.bilateralFilter(y, d=5, sigmaColor=25, sigmaSpace=25)

    # 5. Gated Deblurring via Spectral PSF Estimation
    psf_angle, psf_len, psf_conf = estimate_motion_psf(y)
    if psf_conf > 0.35 and sigma_noise < 16.0:
        psf_k = _line_psf(psf_len, psf_angle, 15)
        y = wiener_deblur(y, psf_k, K=0.03)
    else:
        # Mild edge sharpening
        blur = cv2.GaussianBlur(y, (0, 0), 1.5)
        y = cv2.addWeighted(y, 1.35, blur, -0.35, 0)
        y = np.clip(y, 0, 255).astype(np.uint8)

    # Reconstruct at 96x96, then downsample to 48x48
    enhanced_96 = cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2BGR)
    return cv2.resize(enhanced_96, (48, 48), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# make_views — produces all 3 complementary views (each 48x48 BGR)
# ---------------------------------------------------------------------------

def make_views(bgr: np.ndarray) -> list:
    """
    Produce the 3 complementary preprocessing views (each 48x48 BGR).
    """
    if bgr is None or bgr.size == 0:
        raise ValueError("Invalid image")

    # Aspect-ratio padding (non-destructive for near-square images)
    padded = square_pad_or_stretch(bgr)

    # Canonical 48x48
    ph, pw = padded.shape[:2]
    interp = cv2.INTER_AREA if min(ph, pw) > 48 else cv2.INTER_CUBIC
    bgr_canonical = cv2.resize(padded, (48, 48), interpolation=interp)

    v1 = view_light(padded)
    v2 = view_flat(bgr_canonical)
    v3 = view_gated(bgr)

    return [v1, v2, v3]


# ---------------------------------------------------------------------------
# preprocess_image_v7 — single-image entry point (interface unchanged)
# ---------------------------------------------------------------------------

def preprocess_image_v7(bgr: np.ndarray) -> np.ndarray:
    """
    Standard single-image entry point returning the canonical primary view (48x48 BGR).
    Called by extract_features.py during training feature extraction.
    """
    return make_views(bgr)[0]
