"""
V7/V8 Classical Feature Extraction Module — 3,404-D Multi-Scale, Color-Opponent,
Blur- & Occlusion-Robust Feature Vector (100% Classical CV, Zero Deep Learning).
"""

import cv2
import numpy as np
from skimage.feature import hog
from src.v7.v7_modules import lpq_hist, core_color_feats

FEATURE_GROUPS = [
    # Original V7 groups (2,036 dims)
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
    # Extended Classical V8 groups (+1,368 dims -> 3,404 total)
    ("grid_l12", 144),
    ("grid_a8", 64),
    ("grid_b8", 64),
    ("grid_core12", 144),
    ("hog_a", 216),
    ("hog_b", 216),
    ("hog_midcore", 288),
    ("gabor", 24),
    ("soft_proj", 64),
    ("dir_grad", 16),
    ("lpq_core", 64),
    ("polar", 64),
]

GROUP_SLICES = {}
_idx = 0
for _name, _dim in FEATURE_GROUPS:
    GROUP_SLICES[_name] = slice(_idx, _idx + _dim)
    _idx += _dim

TOTAL_V7_DIM = _idx  # 3,404

HOG_GROUP_NAMES = ("hog_macro_mid", "hog_core", "hog_coarse", "hog_a", "hog_b", "hog_midcore")
GRID_POLAR_GROUP_NAMES = ("grid_l12", "grid_a8", "grid_b8", "grid_core12", "polar")


def get_split_indices():
    """Return index arrays for the 3-way Split-PCA partition (HOG, Grids+Polar, Compact)."""
    hog_idx = np.concatenate([np.arange(GROUP_SLICES[g].start, GROUP_SLICES[g].stop) for g in HOG_GROUP_NAMES])
    grid_idx = np.concatenate([np.arange(GROUP_SLICES[g].start, GROUP_SLICES[g].stop) for g in GRID_POLAR_GROUP_NAMES])
    comp_idx = np.setdiff1d(np.arange(TOTAL_V7_DIM), np.concatenate([hog_idx, grid_idx]))
    return hog_idx, grid_idx, comp_idx


def extract_features_v7(bgr: np.ndarray) -> np.ndarray:
    """
    Extract 3,404-dimensional classical image-processing feature vector from a 48x48 BGR view.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if len(bgr.shape) == 3 else bgr

    # 1. Macro & Mid HOG on full image (800 + 288 = 1,088 dims)
    h8 = hog(gray, orientations=8, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm='L2-Hys').astype(np.float32)
    h12 = hog(gray, orientations=8, pixels_per_cell=(12, 12), cells_per_block=(2, 2), block_norm='L2-Hys').astype(np.float32)
    f_hog_macro = np.concatenate([h8, h12])

    # 2. Fine-grained Core HOG (24x24 core, 600 dims)
    core_gray = gray[12:36, 12:36]
    f_hog_core = hog(core_gray, orientations=6, pixels_per_cell=(4, 4), cells_per_block=(2, 2), block_norm='L2-Hys').astype(np.float32)

    # 3. Coarse HOG (24x24 & 16x16, 160 dims)
    g24 = cv2.resize(gray, (24, 24), interpolation=cv2.INTER_AREA)
    g16 = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA)
    h24 = hog(g24, orientations=8, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm='L2-Hys').astype(np.float32)
    h16 = hog(g16, orientations=8, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm='L2-Hys').astype(np.float32)
    f_hog_coarse = np.concatenate([h24, h16])

    # 4. Connected Components on core (3 dims)
    core_bin = cv2.adaptiveThreshold(core_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 9, 2)
    left_bin = core_bin[:, :12]
    n_cc, _, cc_stats, _ = cv2.connectedComponentsWithStats(core_bin)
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
    top_gy = float(np.mean(gy_left[:8, :])); mid_gy = float(np.mean(gy_left[8:16, :])); bot_gy = float(np.mean(gy_left[16:, :]))
    top_gx = float(np.mean(gx_left[:8, :])); mid_gx = float(np.mean(gx_left[8:16, :])); bot_gx = float(np.mean(gx_left[16:, :]))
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
        area = cv2.contourArea(c); peri = cv2.arcLength(c, True)
        compactness = np.float32((peri ** 2) / (area + 1e-5))
        circularity = np.float32(4.0 * np.pi * area / (peri ** 2 + 1e-5))
        hull = cv2.convexHull(c)
        solidity = np.float32(area / (cv2.contourArea(hull) + 1e-5))
        _, _, w, h = cv2.boundingRect(c)
        extent = np.float32(area / (w * h + 1e-5))
    else:
        compactness, circularity, solidity, extent = 12.5, 0.9, 0.8, 0.7
    f_geom_outer = np.array([compactness, circularity, solidity, extent], dtype=np.float32)

    # 7. Spatial Symmetry (1 dim)
    if np.std(gray) > 1e-4:
        lr_sym = float(np.corrcoef(gray.ravel(), cv2.flip(gray, 1).ravel())[0, 1])
    else:
        lr_sym = 0.0
    f_sym_lr = np.array([lr_sym], dtype=np.float32)

    # 8. Color in HSV + CIELAB (6 dims)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
    tot = float(bgr.shape[0] * bgr.shape[1])
    blue = np.count_nonzero(cv2.inRange(hsv, (100, 40, 40), (135, 255, 255))) / tot
    red1 = cv2.inRange(hsv, (0, 40, 40), (12, 255, 255))
    red2 = cv2.inRange(hsv, (168, 40, 40), (180, 255, 255))
    red = np.count_nonzero(cv2.bitwise_or(red1, red2)) / tot
    f_color_moments = np.array([
        blue, red,
        float(np.mean(lab_u8[:, :, 1]) / 255.0), float(np.std(lab_u8[:, :, 1]) / 255.0),
        float(np.mean(lab_u8[:, :, 2]) / 255.0), float(np.std(lab_u8[:, :, 2]) / 255.0)
    ], dtype=np.float32)

    # 9. Core Color Feats (15 dims)
    f_core_color = core_color_feats(bgr).astype(np.float32)

    # 10. Full-image LPQ Micro-Texture (64 dims)
    f_lpq = lpq_hist(gray, win=5).astype(np.float32)

    # 11. Quad-Partitioned Spatial Descriptors (24 dims)
    gx_full = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy_full = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag_full = np.sqrt(gx_full**2 + gy_full**2)
    ang_full = (np.arctan2(gy_full, gx_full) * 180.0 / np.pi) % 180.0
    quad_feats = []
    for ys in (slice(0, 24), slice(24, 48)):
        for xs in (slice(0, 24), slice(24, 48)):
            qm = mag_full[ys, xs]; qa = ang_full[ys, xs]
            q_mean = float(np.mean(qm)) / 255.0; q_std = float(np.std(qm)) / 255.0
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
    f_annular_rim = np.array([
        rim_mean, rim_center_ratio,
        float(np.mean(gray[:10, :10])) / 255.0, float(np.mean(gray[:10, 38:])) / 255.0,
        float(np.mean(gray[38:, :10])) / 255.0, float(np.mean(gray[38:, 38:])) / 255.0,
    ], dtype=np.float32)

    # 13. Base Stroke & Notch Profile (8 dims)
    base_strip = left_bin[18:24, :]
    bot_fill = float(np.mean(base_strip)) / 255.0
    bot_left_fill = float(np.mean(base_strip[:, :6])) / 255.0
    bot_right_fill = float(np.mean(base_strip[:, 6:])) / 255.0
    bot_lr_ratio = float(bot_left_fill / (bot_right_fill + 1e-4))
    runs = []
    for r in range(base_strip.shape[0]):
        run_len = 0; max_run = 0
        for val in (base_strip[r, :] > 128):
            if val:
                run_len += 1
                if run_len > max_run:
                    max_run = run_len
            else:
                run_len = 0
        runs.append(max_run / 12.0)
    w_top = float(np.sum(left_bin[6, :] > 128))
    w_mid = float(np.sum(left_bin[12, :] > 128))
    w_bot = float(np.sum(left_bin[18, :] > 128))
    f_digit_stroke = np.array([
        bot_fill, bot_left_fill, bot_lr_ratio, float(np.max(runs)),
        float(np.mean(runs)), float((w_top + w_bot) * 0.5 - w_mid) / 12.0,
        float(w_bot / (w_mid + 1e-4)), float(w_mid / 12.0)
    ], dtype=np.float32)

    # 14. Concentric Radial Gradient Profile (6 dims)
    rad_bands = []
    for r_idx in range(6):
        bm = (dist_from_center >= r_idx * 4.0) & (dist_from_center < (r_idx + 1) * 4.0)
        rad_bands.append(float(np.mean(mag_full[bm])) / 255.0 if np.any(bm) else 0.0)
    f_radial_profile = np.array(rad_bands, dtype=np.float32)

    # =========================================================================
    # Extended Classical V8 Groups (+1,368 dims)
    # =========================================================================
    lab = lab_u8.astype(np.float32)
    l_ch, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]

    # 15-18. Normalized Low-Frequency Spatial Appearance Grids (416 dims)
    f_grid_l12 = cv2.resize(l_ch, (12, 12), interpolation=cv2.INTER_AREA).ravel()
    f_grid_l12 = ((f_grid_l12 - f_grid_l12.mean()) / (f_grid_l12.std() + 1e-4)).astype(np.float32)
    f_grid_a8 = ((cv2.resize(a_ch, (8, 8), interpolation=cv2.INTER_AREA).ravel() - 128.0) / 32.0).astype(np.float32)
    f_grid_b8 = ((cv2.resize(b_ch, (8, 8), interpolation=cv2.INTER_AREA).ravel() - 128.0) / 32.0).astype(np.float32)
    core_l28 = l_ch[10:38, 10:38]
    f_grid_core12 = cv2.resize(core_l28, (12, 12), interpolation=cv2.INTER_AREA).ravel()
    f_grid_core12 = ((f_grid_core12 - f_grid_core12.mean()) / (f_grid_core12.std() + 1e-4)).astype(np.float32)

    # 19-20. Opponent-Color HOG on 32x32 LAB a* and b* (432 dims)
    a32 = cv2.resize(a_ch, (32, 32), interpolation=cv2.INTER_AREA)
    b32 = cv2.resize(b_ch, (32, 32), interpolation=cv2.INTER_AREA)
    f_hog_a = hog(a32, orientations=6, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm='L2-Hys').astype(np.float32)
    f_hog_b = hog(b32, orientations=6, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm='L2-Hys').astype(np.float32)

    # 21. Mid-Core HOG on 36x36 [6:42, 6:42] (288 dims)
    f_hog_midcore = hog(l_ch[6:42, 6:42], orientations=8, pixels_per_cell=(9, 9), cells_per_block=(2, 2), block_norm='L2-Hys').astype(np.float32)

    # 22. Multi-Scale Gabor Filter Bank on core [8:40, 8:40] (24 dims)
    core_l = l_ch[8:40, 8:40]
    core_l_norm = (core_l - core_l.mean()) / (core_l.std() + 1e-4)
    gabor_feats = []
    for lambd in (4.0, 7.0, 11.0):
        for t_i in range(4):
            kern = cv2.getGaborKernel((11, 11), sigma=2.2, theta=t_i * np.pi / 4.0, lambd=lambd, gamma=0.6)
            kern -= kern.mean()
            resp = cv2.filter2D(core_l_norm, cv2.CV_32F, kern)
            gabor_feats.extend([float(np.mean(np.abs(resp))), float(np.std(resp))])
    f_gabor = np.array(gabor_feats, dtype=np.float32)

    # 23. Soft Continuous Glyph Projections & 6x6 Darkness Grid on [10:38, 10:38] (64 dims)
    p10, p90 = np.percentile(core_l28, (10, 90))
    dark_soft = np.clip((p90 - core_l28) / (p90 - p10 + 10.0), 0.0, 1.0)
    row_proj = cv2.resize(dark_soft.mean(axis=1, keepdims=True), (1, 14), interpolation=cv2.INTER_AREA).ravel()
    col_proj = cv2.resize(dark_soft.mean(axis=0, keepdims=True), (14, 1), interpolation=cv2.INTER_AREA).ravel()
    grid_6x6 = cv2.resize(dark_soft, (6, 6), interpolation=cv2.INTER_AREA).ravel()
    f_soft_proj = np.concatenate([row_proj, col_proj, grid_6x6]).astype(np.float32)

    # 24. 4-Orientation Directional Gradient Energy in 2x2 left-glyph quadrants (16 dims)
    gx_c = cv2.Sobel(core_l28[:, :14], cv2.CV_32F, 1, 0, ksize=3)
    gy_c = cv2.Sobel(core_l28[:, :14], cv2.CV_32F, 0, 1, ksize=3)
    e0 = np.abs(gx_c); e90 = np.abs(gy_c)
    e45 = np.abs(gx_c + gy_c) * 0.7071; e135 = np.abs(gx_c - gy_c) * 0.7071
    dir_feats = []
    for ys in (slice(0, 14), slice(14, 28)):
        for xs in (slice(0, 7), slice(7, 14)):
            tot_e = float(np.mean(e0[ys, xs] + e90[ys, xs])) + 1e-4
            dir_feats.extend([
                float(np.mean(e0[ys, xs])) / tot_e,
                float(np.mean(e90[ys, xs])) / tot_e,
                float(np.mean(e45[ys, xs])) / tot_e,
                float(np.mean(e135[ys, xs])) / tot_e,
            ])
    f_dir_grad = np.array(dir_feats, dtype=np.float32)

    # 25. Core-Localized LPQ (64 dims)
    f_lpq_core = lpq_hist(np.clip(core_l28, 0, 255).astype(np.uint8), win=5).astype(np.float32)

    # 26. Polar Radial-Angular Grid (4 rings x 8 sectors x 2 channels = 64 dims)
    yy, xx = np.mgrid[:48, :48]
    tt = (np.arctan2(yy - 23.5, xx - 23.5) + np.pi) / (2.0 * np.pi) * 8.0
    l_n = (l_ch - l_ch.mean()) / (l_ch.std() + 1e-4)
    a_n = (a_ch - 128.0) / 32.0
    polar = []
    for ri in range(4):
        rm = (dist_from_center >= ri * 5.5) & (dist_from_center < (ri + 1) * 5.5)
        for ti in range(8):
            sm = rm & (tt >= ti) & (tt < ti + 1)
            if np.any(sm):
                polar.extend([float(l_n[sm].mean()), float(a_n[sm].mean())])
            else:
                polar.extend([0.0, 0.0])
    f_polar = np.array(polar, dtype=np.float32)

    all_parts = [
        f_hog_macro, f_hog_core, f_hog_coarse, f_core_cc, f_glyph_left,
        f_geom_outer, f_sym_lr, f_color_moments, f_core_color, f_lpq,
        f_spatial_quads, f_annular_rim, f_digit_stroke, f_radial_profile,
        f_grid_l12, f_grid_a8, f_grid_b8, f_grid_core12,
        f_hog_a, f_hog_b, f_hog_midcore,
        f_gabor, f_soft_proj, f_dir_grad, f_lpq_core, f_polar,
    ]
    return np.nan_to_num(np.concatenate(all_parts), nan=0.0).astype(np.float32)
