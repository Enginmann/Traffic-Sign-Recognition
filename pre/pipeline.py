"""
Image Restoration and Preprocessing Pipeline for Traffic Sign Recognition.

Optimized & Calibrated for Classical Feature Extractors (HOG, LPQ, Color Moments):
  - Preserves fine numeral geometry (no destructive inpainting on digits).
  - Gray-World white balancing for illumination color constancy.
  - Percentile dynamic range stretching (p2-p98) before adaptive LAB CLAHE.
  - Noise-gated bilateral filtering (preserves 1-2px stroke junctions).
  - Gentle unsharp masking strictly on Luminance (eliminates chromatic fringing & HOG halos).
"""

from typing import Tuple, Dict, Any, Optional
import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Global constants
# ---------------------------------------------------------------------------
TARGET_SIZE: int = 96
UPSCALE_INTERP = cv2.INTER_CUBIC


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def ensure_uint8(image: np.ndarray) -> np.ndarray:
    """Clamp and cast any float/int array to uint8 with contiguous memory."""
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def gray_world_white_balance(bgr: np.ndarray) -> np.ndarray:
    """
    Gray-world assumption: normalize color channels by mean intensity.
    Stabilizes color moments and core color features across different lighting conditions.
    """
    bgr = ensure_uint8(bgr)
    b, g, r = cv2.split(bgr.astype(np.float32))
    mb, mg, mr = np.mean(b) + 1e-4, np.mean(g) + 1e-4, np.mean(r) + 1e-4
    m_avg = (mb + mg + mr) / 3.0
    b = np.clip(b * (m_avg / mb), 0, 255)
    g = np.clip(g * (m_avg / mg), 0, 255)
    r = np.clip(r * (m_avg / mr), 0, 255)
    return cv2.merge([b, g, r]).astype(np.uint8)


def estimate_noise_sigma(gray: np.ndarray) -> float:
    """MAD-of-Laplacian noise estimator to gate smoothing filters."""
    g = gray.astype(np.float32)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = cv2.filter2D(g, -1, k)[1:-1, 1:-1]
    return float(np.median(np.abs(r - np.median(r))) / 0.6745 / 6.0)


def upscale_to_standard(
    image: np.ndarray,
    target_size: int = TARGET_SIZE,
    interp: int = UPSCALE_INTERP,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Upscale any image whose smaller side is below target_size to a square canvas."""
    image = ensure_uint8(image)
    orig_h, orig_w = image.shape[:2]

    if orig_h < target_size or orig_w < target_size:
        upscaled = cv2.resize(image, (target_size, target_size), interpolation=interp)
        return ensure_uint8(upscaled), (orig_h, orig_w)

    return image, (orig_h, orig_w)


# ---------------------------------------------------------------------------
# Stage 1 – LAB L-CLAHE + Percentile Stretch + Bilateral
# ---------------------------------------------------------------------------

def apply_clahe_lab(
    image: np.ndarray,
    clip_limit: float = 2.2,
    tile_grid_size: Tuple[int, int] = (6, 6),
) -> np.ndarray:
    """
    Contrast & Glare Correction (LAB + Percentile Stretch + CLAHE).
    Stretches L channel between p2 and p98 to standardize dynamic range before CLAHE.
    """
    image = ensure_uint8(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    # Dynamic range percentile stretch on L
    p2, p98 = np.percentile(l_ch, (2, 98))
    if p98 - p2 > 6:
        l_ch = np.clip((l_ch.astype(np.float32) - p2) * 255.0 / (p98 - p2), 0, 255).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l_ch)

    enhanced = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    return ensure_uint8(enhanced)


def apply_bilateral(
    image: np.ndarray,
    d: int = 5,
    sigma_color: float = 35.0,
    sigma_space: float = 25.0,
) -> np.ndarray:
    """Edge-preserving bilateral smoothing calibrated to avoid blurring thin numeral strokes."""
    image = ensure_uint8(image)
    return ensure_uint8(
        cv2.bilateralFilter(image, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    )


def apply_clahe_bilateral(
    image: np.ndarray,
    clip_limit: float = 2.2,
    tile_grid_size: Tuple[int, int] = (6, 6),
    d: int = 5,
    sigma_color: float = 35.0,
    sigma_space: float = 25.0,
) -> np.ndarray:
    """Composite LAB CLAHE followed by calibrated bilateral smoothing."""
    clahe_img = apply_clahe_lab(image, clip_limit=clip_limit, tile_grid_size=tile_grid_size)
    return apply_bilateral(clahe_img, d=d, sigma_color=sigma_color, sigma_space=sigma_space)


# ---------------------------------------------------------------------------
# Stage 2 – Smart Streak & Noise-Gated Impulse Removal
# ---------------------------------------------------------------------------

def remove_streak_impulse_noise(
    image: np.ndarray,
    median_ksize: int = 3,
    white_spike_thresh: int = 245,
    noise_sigma: Optional[float] = None,
) -> np.ndarray:
    """
    Non-destructive impulse noise and white streak removal.
    If noise is low (< 8.0), skips median blur to prevent rounding thin digit corners.
    """
    image = ensure_uint8(image)

    # Estimate noise if not provided
    if noise_sigma is None:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        noise_sigma = estimate_noise_sigma(gray)

    # Only apply median blur if actual noise is present
    if noise_sigma > 8.0:
        base = cv2.medianBlur(image, median_ksize)
    else:
        base = image

    # Selective suppression of near-white saturated outlier streaks
    lab = cv2.cvtColor(base, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0]
    spike_mask = (l_ch > white_spike_thresh).astype(np.uint8)

    if spike_mask.any():
        smoothed = cv2.GaussianBlur(base, (5, 5), sigmaX=1.0)
        spike_mask_3ch = np.stack([spike_mask] * 3, axis=-1)
        result = np.where(spike_mask_3ch, smoothed, base).astype(np.uint8)
    else:
        result = base

    return ensure_uint8(result)


# ---------------------------------------------------------------------------
# Stage 3 – Smart Occlusion Inpainting (Protected Against Digit Erasure)
# ---------------------------------------------------------------------------

def mitigate_dark_occlusions(
    image: np.ndarray,
    dark_thresh: int = 10,
    min_area_ratio: float = 0.05,
    inpaint_radius: int = 4,
    dilate_ksize: int = 3,
    protect_center: bool = True,
) -> np.ndarray:
    """
    Smart Dark Polygon Occlusion Mitigation with Center Protection.
    Protects the central 65% circular region of the sign so numerals ('20', '30')
    and silhouettes (truck, crossroad) are NEVER erased.
    """
    image = ensure_uint8(image)
    h, w = image.shape[:2]
    total_pixels = float(h * w)

    pitch_black = np.all(image < dark_thresh, axis=2).astype(np.uint8)
    raw_ratio = pitch_black.sum() / total_pixels

    if raw_ratio == 0 or raw_ratio > 0.70:
        return image.copy()

    # Center protection mask: never inpaint inside inner circle
    if protect_center:
        center_mask = np.zeros((h, w), dtype=np.uint8)
        cx, cy = w // 2, h // 2
        r_inner = int(min(cx, cy) * 0.65)
        cv2.circle(center_mask, (cx, cy), r_inner, 1, -1)
        pitch_black[center_mask == 1] = 0

    if pitch_black.sum() == 0:
        return image.copy()

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(pitch_black, connectivity=8)
    min_area_px = int(min_area_ratio * total_pixels)
    qualified_mask = np.zeros_like(pitch_black, dtype=np.uint8)

    for lbl in range(1, n_labels):
        component_area = int(stats[lbl, cv2.CC_STAT_AREA])
        if component_area >= min_area_px:
            qualified_mask[labels == lbl] = 255

    if qualified_mask.sum() == 0:
        return image.copy()

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (dilate_ksize, dilate_ksize))
    dilated = cv2.dilate(qualified_mask, kernel, iterations=1)
    inpainted = cv2.inpaint(image, dilated, inpaintRadius=inpaint_radius, flags=cv2.INPAINT_TELEA)
    return ensure_uint8(inpainted)


# ---------------------------------------------------------------------------
# Stage 4 – Unsharp Masking on Luminance (Halo & Fringing Free)
# ---------------------------------------------------------------------------

def apply_unsharp_mask(
    image: np.ndarray,
    blur_sigma: float = 1.2,
    strength: float = 1.25,
    blend_weight: float = -0.25,
) -> np.ndarray:
    """
    Calibrated Luminance-Only Unsharp Masking.
    Applies gentle sharpening to the LAB L-channel only.
    Avoids chromatic fringing and eliminates artificial HOG edge halos.
    """
    image = ensure_uint8(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    blurred = cv2.GaussianBlur(l, (0, 0), sigmaX=blur_sigma)
    sharpened = cv2.addWeighted(l, strength, blurred, blend_weight, 0)
    l_sharp = np.clip(sharpened, 0, 255).astype(np.uint8)

    return ensure_uint8(cv2.cvtColor(cv2.merge([l_sharp, a, b]), cv2.COLOR_LAB2BGR))


# ---------------------------------------------------------------------------
# Combined Restoration Pipeline
# ---------------------------------------------------------------------------

def apply_combined_restoration(
    image: np.ndarray,
    clahe_clip: float = 2.2,
    tile_grid_size: Tuple[int, int] = (6, 6),
    bilateral_d: int = 5,
    bilateral_sigma_color: float = 35.0,
    bilateral_sigma_space: float = 25.0,
    enable_inpaint: bool = False,
    sharp_sigma: float = 1.2,
    sharp_strength: float = 1.25,
    sharp_blend: float = -0.25,
) -> np.ndarray:
    """
    Full Calibrated Multi-Stage Restoration Pipeline.
    1. Gray-world white balance.
    2. LAB CLAHE with p2-p98 dynamic range stretch.
    3. Noise-gated bilateral smoothing.
    4. Streak removal (noise-gated median + selective spike suppression).
    5. Safe inpainting (disabled by default to protect digits).
    6. Luminance-only gentle unsharp masking.
    """
    # 0. Gray-world color cast correction
    step0 = gray_world_white_balance(image)

    # Measure noise floor
    gray = cv2.cvtColor(step0, cv2.COLOR_BGR2GRAY)
    noise_sigma = estimate_noise_sigma(gray)

    # 1. LAB CLAHE + Dynamic Range Stretch
    step1 = apply_clahe_lab(step0, clip_limit=clahe_clip, tile_grid_size=tile_grid_size)

    # 2. Noise-gated bilateral smoothing
    if noise_sigma > 8.0:
        step2 = apply_bilateral(
            step1, d=bilateral_d,
            sigma_color=bilateral_sigma_color,
            sigma_space=bilateral_sigma_space
        )
    else:
        # Very gentle smoothing for clean images
        step2 = apply_bilateral(step1, d=5, sigma_color=20.0, sigma_space=15.0)

    # 3. Streak removal (noise-gated)
    step3 = remove_streak_impulse_noise(step2, noise_sigma=noise_sigma)

    # 4. Inpainting (only if explicitly enabled with center protection)
    if enable_inpaint:
        step4 = mitigate_dark_occlusions(step3, protect_center=True)
    else:
        step4 = step3

    # 5. Luminance-only gentle sharpening
    step5 = apply_unsharp_mask(
        step4,
        blur_sigma=sharp_sigma,
        strength=sharp_strength,
        blend_weight=sharp_blend
    )

    return ensure_uint8(step5)
