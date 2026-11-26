"""
V7 Feature Extraction Module — Blur & Occlusion Robust
-------------------------------------------------------
Implements Phase D of V7 Strategy:
- Replaces LBP with Local Phase Quantization (LPQ, 64 dims) — blur invariant.
- Adds core_color_feats (15 dims) — red/blue/black/white core fractions, survives blur/fog.
- Adds coarse HOG (160 dims) — at 24x24 and 16x16 scales, blur-robust macro shape.
- Preserves fine HOG, connected components, tri-band glyph gradients, contour geometry.
- Preserves quad-partitioned spatial descriptors for center occlusion tolerance.
- Preserves annular rim, digit base stroke, and concentric radial profiles.
- Exports exact group slices for group-wise variance scaling (Phase D5).
"""

import cv2
import numpy as np
from skimage.feature import hog
from src.v7.v7_modules import lpq_hist, core_color_feats

# Feature group specifications for group-wise scaling
FEATURE_GROUPS = [
    ("hog_macro_mid", 1088),
    ("hog_core", 600),
    ("hog_coarse", 160),
    ("core_cc", 3),
    ("glyph_left", 51),
    ("geom_outer", 4),
    ("sym_lr", 1),
    ("color_moments", 6),
    ("core_color", 15),
    ("lpq", 64),
    ("spatial_quads", 24),
    ("annular_rim", 6),
    ("digit_stroke", 8),
    ("radial_profile", 6),
]

# Compute group slices
GROUP_SLICES = {}
_idx = 0
for _name, _dim in FEATURE_GROUPS:
    GROUP_SLICES[_name] = slice(_idx, _idx + _dim)
    _idx += _dim

TOTAL_V7_DIM = _idx


def extract_features_v7(bgr: np.ndarray) -> np.ndarray:
    """
    Extract 1,974-dimensional blur- and occlusion-robust classical feature vector.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if len(bgr.shape) == 3 else bgr

    # 1. Macro & Mid HOG on full image (1,152 + 324 = 1,476 dims)
    h8 = hog(gray, orientations=8, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm='L2-Hys').astype(np.float32)
    h12 = hog(gray, orientations=8, pixels_per_cell=(12, 12), cells_per_block=(2, 2), block_norm='L2-Hys').astype(np.float32)
    f_hog_macro = np.concatenate([h8, h12])

    # 2. Fine-grained Core HOG (24x24 core, 150 dims)
    core_gray = gray[12:36, 12:36]
    f_hog_core = hog(core_gray, orientations=6, pixels_per_cell=(4, 4), cells_per_block=(2, 2), block_norm='L2-Hys').astype(np.float32)

    # 3. Coarse HOG (Phase D3: blur-robust macro shape info, 128 + 32 = 160 dims)
    g24 = cv2.resize(gray, (24, 24), interpolation=cv2.INTER_AREA)
    g16 = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA)
    h24 = hog(g24, orientations=8, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm='L2-Hys').astype(np.float32)
    h16 = hog(g16, orientations=8, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm='L2-Hys').astype(np.float32)
    f_hog_coarse = np.concatenate([h24, h16])

    # 4. Connected Components on core (3 dims)
    core_bin = cv2.adaptiveThreshold(core_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 9, 2)
    left_bin = core_bin[:, :12]
    n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(core_bin)
    areas = [cc_stats[i, cv2.CC_STAT_AREA] for i in range(1, n_cc) if cc_stats[i, cv2.CC_STAT_AREA] > 8]
    n_components = float(len(areas))
    if len(areas) > 0:
        max_idx = 1 + np.argmax([cc_stats[i, cv2.CC_STAT_AREA] for i in range(1, n_cc)])
        max_w = float(cc_stats[max_idx, cv2.CC_STAT_WIDTH])
        max_h = float(cc_stats[max_idx, cv2.CC_STAT_HEIGHT])
        max_aspect = max_w / (max_h + 1e-5)
        max_area_ratio = float(cc_stats[max_idx, cv2.CC_STAT_AREA]) / (24.0 * 24.0)
    else:
        max_aspect = 0.0
        max_area_ratio = 0.0
    f_core_cc = np.array([n_components, max_aspect, max_area_ratio], dtype=np.float32)

    # 5. Left Glyph Tri-Band Gradient & Profile Features (51 dims)
    left_gray = core_gray[:, :12]
    gx_left = np.abs(cv2.Sobel(left_gray, cv2.CV_32F, 1, 0, ksize=3))
    gy_left = np.abs(cv2.Sobel(left_gray, cv2.CV_32F, 0, 1, ksize=3))

    top_gy = float(np.mean(gy_left[:8, :]))
    mid_gy = float(np.mean(gy_left[8:16, :]))
    bot_gy = float(np.mean(gy_left[16:, :]))
    top_gx = float(np.mean(gx_left[:8, :]))
    mid_gx = float(np.mean(gx_left[8:16, :]))
    bot_gx = float(np.mean(gx_left[16:, :]))
    cleft_ratio = float(mid_gy / (bot_gy + 1e-5))
    band_feats = np.array([top_gy, mid_gy, bot_gy, top_gx, mid_gx, bot_gx, cleft_ratio], dtype=np.float32)

    left_h_prof = (np.sum(left_bin, axis=1) / (255.0 * 12.0)).astype(np.float32)
    left_v_prof = (np.sum(left_bin, axis=0) / (255.0 * 24.0)).astype(np.float32)
    center_gap = np.array([np.sum(core_bin[:, 10:14]) / (255.0 * 24.0 * 4.0)], dtype=np.float32)

    m_left = cv2.moments(left_bin)
    hu_left = cv2.HuMoments(m_left).flatten()
    hu_left_log = (-np.sign(hu_left) * np.log10(np.abs(hu_left) + 1e-10)).astype(np.float32)
    f_glyph_left = np.concatenate([band_feats, left_h_prof, left_v_prof, center_gap, hu_left_log])

    # 6. Geometric Shape & Outer Contour (4 dims)
    _, thresh_outer = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(thresh_outer, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)
        peri = cv2.arcLength(c, True)
        compactness = np.float32((peri ** 2) / (area + 1e-5))
        circularity = np.float32(4.0 * np.pi * area / (peri ** 2 + 1e-5))
        hull = cv2.convexHull(c)
        solidity = np.float32(area / (cv2.contourArea(hull) + 1e-5))
        x, y, w, h = cv2.boundingRect(c)
        extent = np.float32(area / (w * h + 1e-5))
    else:
        compactness, circularity, solidity, extent = 12.5, 0.9, 0.8, 0.7
    f_geom_outer = np.array([compactness, circularity, solidity, extent], dtype=np.float32)

    # 7. Spatial Symmetry (1 dim)
    if np.std(gray) > 1e-4:
        gray_flip = cv2.flip(gray, 1)
        lr_sym = float(np.corrcoef(gray.ravel(), gray_flip.ravel())[0, 1])
    else:
        lr_sym = 0.0
    f_sym_lr = np.array([lr_sym], dtype=np.float32)

    # 8. Color in HSV + CIELAB (6 dims)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
    tot = float(bgr.shape[0] * bgr.shape[1])

    blue = np.count_nonzero(cv2.inRange(hsv, (100, 40, 40), (135, 255, 255))) / tot
    red1 = cv2.inRange(hsv, (0, 40, 40), (12, 255, 255))
    red2 = cv2.inRange(hsv, (168, 40, 40), (180, 255, 255))
    red = np.count_nonzero(cv2.bitwise_or(red1, red2)) / tot

    mean_a = float(np.mean(lab[:, :, 1]) / 255.0)
    std_a = float(np.std(lab[:, :, 1]) / 255.0)
    mean_b = float(np.mean(lab[:, :, 2]) / 255.0)
    std_b = float(np.std(lab[:, :, 2]) / 255.0)
    f_color_moments = np.array([blue, red, mean_a, std_a, mean_b, std_b], dtype=np.float32)

    # 9. Core Color Feats (Phase D2: 15 dims)
    f_core_color = core_color_feats(bgr).astype(np.float32)

    # 10. LPQ Micro-Texture (Phase D1: 64 dims)
    f_lpq = lpq_hist(gray, win=5).astype(np.float32)

    # 11. Quad-Partitioned Spatial Descriptors (24 dims)
    gx_full = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy_full = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag_full = np.sqrt(gx_full**2 + gy_full**2)
    ang_full = (np.arctan2(gy_full, gx_full) * 180.0 / np.pi) % 180.0

    quads_mag = [mag_full[:24, :24], mag_full[:24, 24:], mag_full[24:, :24], mag_full[24:, 24:]]
    quads_ang = [ang_full[:24, :24], ang_full[:24, 24:], ang_full[24:, :24], ang_full[24:, 24:]]
    quad_feats = []
    for qm, qa in zip(quads_mag, quads_ang):
        q_mean = float(np.mean(qm)) / 255.0
        q_std  = float(np.std(qm)) / 255.0
        if float(np.sum(qm)) > 1e-4:
            ang_hist, _ = np.histogram(qa, bins=4, range=(0, 180), weights=qm, density=True)
        else:
            ang_hist = np.zeros(4, dtype=np.float32)
        quad_feats.extend([q_mean, q_std] + ang_hist.tolist())
    f_spatial_quads = np.nan_to_num(np.array(quad_feats, dtype=np.float32), nan=0.0)

    # 12. Outer Annular Rim & 4-Corner Ratios (6 dims)
    y_coords, x_coords = np.ogrid[:48, :48]
    dist_from_center = np.sqrt((x_coords - 23.5)**2 + (y_coords - 23.5)**2)
    rim_mask = (dist_from_center >= 14.0) & (dist_from_center <= 22.5)
    center_mask = dist_from_center < 14.0
    
    rim_mean = float(np.mean(gray[rim_mask])) / 255.0
    center_mean = float(np.mean(gray[center_mask])) / 255.0
    rim_center_ratio = float(rim_mean / (center_mean + 1e-4))
    
    c_tl = float(np.mean(gray[:10, :10])) / 255.0
    c_tr = float(np.mean(gray[:10, 38:])) / 255.0
    c_bl = float(np.mean(gray[38:, :10])) / 255.0
    c_br = float(np.mean(gray[38:, 38:])) / 255.0
    f_annular_rim = np.array([rim_mean, rim_center_ratio, c_tl, c_tr, c_bl, c_br], dtype=np.float32)

    # 13. Enhanced "2" vs "3" Base Stroke & Notch Profile (8 dims)
    base_strip = left_bin[18:24, :]
    bot_fill = float(np.mean(base_strip)) / 255.0
    bot_left_fill = float(np.mean(base_strip[:, :6])) / 255.0
    bot_right_fill = float(np.mean(base_strip[:, 6:])) / 255.0
    bot_lr_ratio = float(bot_left_fill / (bot_right_fill + 1e-4))
    
    runs = []
    for r in range(base_strip.shape[0]):
        row_b = base_strip[r, :] > 128
        run_len = 0
        max_run = 0
        for val in row_b:
            if val:
                run_len += 1
                if run_len > max_run: max_run = run_len
            else:
                run_len = 0
        runs.append(max_run / 12.0)
    max_base_run = float(np.max(runs))
    mean_base_run = float(np.mean(runs))
    
    w_top = float(np.sum(left_bin[6, :] > 128))
    w_mid = float(np.sum(left_bin[12, :] > 128))
    w_bot = float(np.sum(left_bin[18, :] > 128))
    notch_depth = float((w_top + w_bot) * 0.5 - w_mid) / 12.0
    base_stroke_ratio = float(w_bot / (w_mid + 1e-4))
    
    f_digit_stroke = np.array([
        bot_fill, bot_left_fill, bot_lr_ratio, max_base_run,
        mean_base_run, notch_depth, base_stroke_ratio, float(w_mid / 12.0)
    ], dtype=np.float32)

    # 14. Concentric Radial Gradient Profile (6 dims)
    rad_bands = []
    for r_idx in range(6):
        r_inner = r_idx * 4.0
        r_outer = (r_idx + 1) * 4.0
        band_mask = (dist_from_center >= r_inner) & (dist_from_center < r_outer)
        if np.any(band_mask):
            rad_bands.append(float(np.mean(mag_full[band_mask])) / 255.0)
        else:
            rad_bands.append(0.0)
    f_radial_profile = np.array(rad_bands, dtype=np.float32)

    # Assemble and return complete V7 feature vector
    all_parts = [
        f_hog_macro, f_hog_core, f_hog_coarse, f_core_cc, f_glyph_left,
        f_geom_outer, f_sym_lr, f_color_moments, f_core_color, f_lpq,
        f_spatial_quads, f_annular_rim, f_digit_stroke, f_radial_profile
    ]
    return np.nan_to_num(np.concatenate(all_parts), nan=0.0)
