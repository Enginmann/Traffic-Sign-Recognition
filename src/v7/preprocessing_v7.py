"""
V7 Preprocessing Module — Multi-View Gated Architecture
-------------------------------------------------------
Implements Phase C of V7 Strategy:
- Resolution rule: denoise/deblur at 96x96 working resolution, then downsample to 48x48.
- Non-square rule: pad with background instead of stretching if aspect ratio != 1:1.
- Gated adaptive stages:
    * Ellipse rectify only if chroma rim ellipse fits with eccentricity >= 1.30 and IoU >= 0.80.
    * Denoising strength gated by MAD noise floor estimation.
    * Motion deblurring gated by spectral PSF confidence > 0.35.
- Multi-view generation:
    * V_light: Safe default (gray-world + percentile stretch + CLAHE).
    * V_flat:  Retinex illumination flattening (shadow/glare invariant).
    * V_gated: Gated adaptive V6 chain (rectify + noise + Wiener deblur).
"""

import cv2
import numpy as np
from src.v7.v7_modules import estimate_noise_sigma, estimate_motion_psf, _line_psf, wiener_deblur, ellipse_rectify
from src.v7.robust_io import square_pad_or_stretch


def gray_world_white_balance(bgr: np.ndarray) -> np.ndarray:
    """Gray-world assumption: normalize color channels by mean intensity."""
    b, g, r = cv2.split(bgr.astype(np.float32))
    mb, mg, mr = np.mean(b) + 1e-4, np.mean(g) + 1e-4, np.mean(r) + 1e-4
    m_avg = (mb + mg + mr) / 3.0
    b = np.clip(b * (m_avg / mb), 0, 255)
    g = np.clip(g * (m_avg / mg), 0, 255)
    r = np.clip(r * (m_avg / mr), 0, 255)
    return cv2.merge([b, g, r]).astype(np.uint8)


def view_light(bgr_48: np.ndarray) -> np.ndarray:
    """View 1: Safe, non-regressive baseline view."""
    wb = gray_world_white_balance(bgr_48)
    ycrcb = cv2.cvtColor(wb, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    
    p2, p98 = np.percentile(y, (2, 98))
    if p98 - p2 > 6:
        y = np.clip((y.astype(np.float32) - p2) * 255.0 / (p98 - p2), 0, 255).astype(np.uint8)
        
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6))
    y = clahe.apply(y)
    
    # Mild unsharp
    blur = cv2.GaussianBlur(y, (0, 0), 1.2)
    y_sharp = cv2.addWeighted(y, 1.25, blur, -0.25, 0)
    y_sharp = np.clip(y_sharp, 0, 255).astype(np.uint8)
    
    return cv2.cvtColor(cv2.merge([y_sharp, cr, cb]), cv2.COLOR_YCrCb2BGR)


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


def view_gated(bgr_input: np.ndarray) -> np.ndarray:
    """View 3: Gated adaptive enhancement with deconvolution and noise control."""
    h, w = bgr_input.shape[:2]
    # Work at 96x96 resolution for accurate PSF & noise measurement
    work_img = cv2.resize(bgr_input, (96, 96), interpolation=cv2.INTER_CUBIC if w < 96 else cv2.INTER_AREA)
    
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
        y = np.clip((y.astype(np.float32) - p2) * 255.0 / (p98 - p2), 0, 255).astype(np.uint8)
        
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


def make_views(bgr: np.ndarray) -> list[np.ndarray]:
    """
    Produce the 3 complementary preprocessing views (each 48x48 BGR).
    """
    if bgr is None or bgr.size == 0:
        raise ValueError("Invalid image")
        
    h, w = bgr.shape[:2]
    # Check aspect ratio
    aspect = max(h, w) / (min(h, w) + 1e-5)
    if aspect > 1.25:
        bgr_canonical = square_pad_or_stretch(bgr, target=48)
    else:
        bgr_canonical = cv2.resize(bgr, (48, 48), interpolation=cv2.INTER_AREA if min(h, w) > 48 else cv2.INTER_CUBIC)
        
    v1 = view_light(bgr_canonical)
    v2 = view_flat(bgr_canonical)
    v3 = view_gated(bgr)
    
    return [v1, v2, v3]


def preprocess_image_v7(bgr: np.ndarray) -> np.ndarray:
    """
    Standard single-image entry point returning the canonical primary view (48x48 BGR).
    """
    return make_views(bgr)[0]
