import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import joblib
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.svm import SVC
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import track_aware_train_test_split
from src.v7.features_v7 import GROUP_SLICES, TOTAL_V7_DIM, get_split_indices
from src.v7.eval_harness import cluster_bootstrap_ci
from src.v7.svm_export import export_multiview_bundle, load_bundle

CLASS_NAMES = [
    "Class 0: Speed 20",
    "Class 1: Speed 30",
    "Class 2: No Heavy Trucks",
    "Class 3: Priority at Intersection",
    "Class 4: Go Straight"
]

VIEW_NAMES = ["V_light", "V_flat", "V_gated"]
VIEW_WEIGHTS = np.array([0.45, 0.30, 0.25], dtype=np.float64)
BLOCK_WEIGHTS = np.array([1.20, 0.85, 1.00], dtype=np.float64)
PCA_HOG_DIM = 200
PCA_GRID_DIM = 100
SVM_C = 16.0
SVM_CLASS_WEIGHTS = {0: 2.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}
CAL_CLASS_WEIGHTS = {0: 1.40, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}

# Diverse boosted-tree ensemble settings (on V_light and V_flat)
HGB_VIEWS = [0, 1]
HGB_WEIGHTS = np.array([0.55, 0.45], dtype=np.float64)
HGB_BLEND = 0.12
HGB_PCA_HOG_DIM = 80
HGB_PCA_GRID_DIM = 40
HGB_CLASS_WEIGHTS = {0: 2.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}

# Binary "20 vs 30" (Class 0 vs Class 1) 3-View Inner-Digit Specialist
BIN01_ALPHA = 0.90
BIN01_VIEW_WEIGHTS = np.array([0.25, 0.50, 0.25], dtype=np.float64)
BIN01_CAL_CW = {0: 1.55, 1: 1.0}
BIN01_BLOCK_WEIGHTS = np.array([1.15, 0.90, 1.00], dtype=np.float64)
BIN01_PCA_HOG_DIM = 150
BIN01_PCA_GRID_DIM = 48

GLYPH_WEIGHT_OVERRIDES = {
    "hog_macro_mid": 0.030,
    "hog_core":      0.085,
    "hog_midcore":   0.075,
    "hog_coarse":    0.075,
    "hog_a":         0.068,
    "hog_b":         0.068,
    "grid_l12":      0.070,
    "grid_core12":   0.110,
    "grid_a8":       0.125,
    "grid_b8":       0.125,
    "polar":         0.110,
    "digit_stroke":  0.350,
    "dir_grad":      0.300,
    "soft_proj":     0.180,
    "core_color":    0.250,
    "lpq_core":      0.160,
    "lpq":           0.125,
    "gabor":         0.200,
    "glyph_left":    0.160,
}


def build_group_weight_vector() -> np.ndarray:
    """Group-wise variance weights (~1/sqrt(dim), with glyph/color emphasis)."""
    w = np.ones(TOTAL_V7_DIM, dtype=np.float64)
    for gname, sl in GROUP_SLICES.items():
        dim = sl.stop - sl.start
        w[sl] = min(0.25, 1.0 / np.sqrt(dim))
    for gname, val in GLYPH_WEIGHT_OVERRIDES.items():
        w[GROUP_SLICES[gname]] = val
    return w


def _get_bin01_indices():
    hog_i = np.concatenate([np.arange(GROUP_SLICES[g].start, GROUP_SLICES[g].stop) for g in ("hog_core", "hog_midcore")])
    grid_i = np.arange(GROUP_SLICES["grid_core12"].start, GROUP_SLICES["grid_core12"].stop)
    comp_i = np.concatenate([np.arange(GROUP_SLICES[g].start, GROUP_SLICES[g].stop) for g in (
        "core_cc", "glyph_left", "core_color", "digit_stroke", "gabor", "soft_proj", "dir_grad", "lpq_core"
    )])
    return hog_i, grid_i, comp_i


def _fit_transform_split_pca(X_train_raw, gw_vec, hog_idx, grid_idx, comp_idx, ph_dim, pg_dim, bw, X_eval_raw=None, seed=42):
    wh, wg, wc = bw
    scaler = StandardScaler()
    A = scaler.fit_transform(X_train_raw.astype(np.float64)) * gw_vec

    pca_hog = PCA(n_components=ph_dim, random_state=seed)
    Ah = normalize(pca_hog.fit_transform(normalize(A[:, hog_idx], norm='l2')), norm='l2') * wh

    pca_grid = PCA(n_components=pg_dim, random_state=seed)
    Ag = normalize(pca_grid.fit_transform(normalize(A[:, grid_idx], norm='l2')), norm='l2') * wg

    Ac = normalize(A[:, comp_idx], norm='l2') * wc
    Z_train = normalize(np.hstack([Ah, Ag, Ac]), norm='l2')

    if X_eval_raw is None:
        return scaler, pca_hog, pca_grid, Z_train

    B = scaler.transform(X_eval_raw.astype(np.float64)) * gw_vec
    Bh = normalize(pca_hog.transform(normalize(B[:, hog_idx], norm='l2')), norm='l2') * wh
    Bg = normalize(pca_grid.transform(normalize(B[:, grid_idx], norm='l2')), norm='l2') * wg
    Bc = normalize(B[:, comp_idx], norm='l2') * wc
    Z_eval = normalize(np.hstack([Bh, Bg, Bc]), norm='l2')
    return scaler, pca_hog, pca_grid, Z_train, Z_eval


def _fit_transform_tree_feats(X_train_raw, scaler, gw_vec, X_eval_raw=None, seed=42):
    hog_idx, grid_idx, comp_idx = get_split_indices()
    A = scaler.transform(X_train_raw.astype(np.float64)) * gw_vec
    ph_t = PCA(n_components=HGB_PCA_HOG_DIM, random_state=seed)
    Ah = ph_t.fit_transform(normalize(A[:, hog_idx], norm='l2'))
    pg_t = PCA(n_components=HGB_PCA_GRID_DIM, random_state=seed)
    Ag = pg_t.fit_transform(normalize(A[:, grid_idx], norm='l2'))
    Z_tr = np.hstack([Ah, Ag, A[:, comp_idx]])
    if X_eval_raw is None:
        return ph_t, pg_t, Z_tr
    B = scaler.transform(X_eval_raw.astype(np.float64)) * gw_vec
    Bh = ph_t.transform(normalize(B[:, hog_idx], norm='l2'))
    Bg = pg_t.transform(normalize(B[:, grid_idx], norm='l2'))
    Z_ev = np.hstack([Bh, Bg, B[:, comp_idx]])
    return ph_t, pg_t, Z_tr, Z_ev


def _train_single_view(view_idx, X_tr, y_tr, train_groups, X_te, gw_vec, seed=42):
    vname = VIEW_NAMES[view_idx]
    hog_idx, grid_idx, comp_idx = get_split_indices()
    print(f"\n--- Training View {view_idx+1}/3: {vname} ---", flush=True)
    t0 = time.time()

    scaler, pca_hog, pca_grid, Z_tr, Z_te = _fit_transform_split_pca(
        X_tr, gw_vec, hog_idx, grid_idx, comp_idx, PCA_HOG_DIM, PCA_GRID_DIM, BLOCK_WEIGHTS, X_te, seed=seed
    )
    svc = SVC(
        C=SVM_C, kernel='rbf', gamma='scale',
        class_weight=SVM_CLASS_WEIGHTS, decision_function_shape='ovo',
        cache_size=600, random_state=seed
    )
    svc.fit(Z_tr, y_tr)
    print(f"  [{vname}] Main SVM fit in {time.time() - t0:.1f}s (SVs={len(svc.support_)}/{len(y_tr)}, dim={Z_tr.shape[1]})", flush=True)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds_data = list(sgkf.split(X_tr, y_tr, train_groups))
    oof_dec = np.zeros((len(y_tr), 10), dtype=np.float64)

    def run_fold(fold_info):
        f_num, (f_tr, f_val) = fold_info
        ft0 = time.time()
        _, _, _, Z_f_tr, Z_f_val = _fit_transform_split_pca(
            X_tr[f_tr], gw_vec, hog_idx, grid_idx, comp_idx, PCA_HOG_DIM, PCA_GRID_DIM, BLOCK_WEIGHTS, X_tr[f_val], seed=seed
        )
        f_svm = SVC(
            C=SVM_C, kernel='rbf', gamma='scale',
            class_weight=SVM_CLASS_WEIGHTS, decision_function_shape='ovo',
            cache_size=400, random_state=seed
        )
        f_svm.fit(Z_f_tr, y_tr[f_tr])
        dec = f_svm.decision_function(Z_f_val)
        return f_num, f_val, dec, time.time() - ft0

    t_oof = time.time()
    with ThreadPoolExecutor(max_workers=5) as pool:
        for f_num, f_val, dec, f_dur in pool.map(run_fold, [(i + 1, f) for i, f in enumerate(folds_data)]):
            oof_dec[f_val] = dec
            print(f"  [{vname}] OOF Fold {f_num}/5 done ({f_dur:.1f}s)", flush=True)

    calibrator = LogisticRegression(class_weight=CAL_CLASS_WEIGHTS, max_iter=500, random_state=seed)
    calibrator.fit(oof_dec, y_tr)

    oof_proba = np.zeros((len(y_tr), 5), dtype=np.float64)
    for f_tr, f_val in folds_data:
        c_f = LogisticRegression(class_weight=CAL_CLASS_WEIGHTS, max_iter=500, random_state=seed)
        c_f.fit(oof_dec[f_tr], y_tr[f_tr])
        oof_proba[f_val] = c_f.predict_proba(oof_dec[f_val])

    te_dec = svc.decision_function(Z_te)
    te_proba = calibrator.predict_proba(te_dec)

    print(f"  [{vname}] OOF CV + calibration complete in {time.time() - t_oof:.1f}s", flush=True)
    return {
        "scaler": scaler,
        "pca_hog": pca_hog,
        "pca_grid": pca_grid,
        "svc": svc,
        "calibrator": calibrator,
    }, oof_proba, te_proba


def _train_hgb_view(view_idx, scaler, X_tr, y_tr, train_groups, X_te, gw_vec, seed=42):
    vname = VIEW_NAMES[view_idx]
    print(f"\n--- Training HistGradientBoosting ({vname}, cw={HGB_CLASS_WEIGHTS}) ---", flush=True)
    t0 = time.time()

    ph_t, pg_t, Z_tr, Z_te = _fit_transform_tree_feats(X_tr, scaler, gw_vec, X_te, seed=seed)
    hgb = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.08, max_leaf_nodes=48,
        l2_regularization=2.0, class_weight=HGB_CLASS_WEIGHTS, random_state=seed
    )
    hgb.fit(Z_tr, y_tr)
    te_proba = hgb.predict_proba(Z_te)
    print(f"  [{vname} HistGB] Main fit in {time.time() - t0:.1f}s (dim={Z_tr.shape[1]})", flush=True)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds_data = list(sgkf.split(X_tr, y_tr, train_groups))
    oof_proba = np.zeros((len(y_tr), 5), dtype=np.float64)

    # Sequential folds to avoid OpenMP thread oversubscription inside HistGB
    t_oof = time.time()
    for f_num, (f_tr, f_val) in enumerate(folds_data, 1):
        ft0 = time.time()
        sc_f = StandardScaler().fit(X_tr[f_tr].astype(np.float64))
        _, _, Zf_tr, Zf_val = _fit_transform_tree_feats(X_tr[f_tr], sc_f, gw_vec, X_tr[f_val], seed=seed)
        hf = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.08, max_leaf_nodes=48,
            l2_regularization=2.0, class_weight=HGB_CLASS_WEIGHTS, random_state=seed
        )
        hf.fit(Zf_tr, y_tr[f_tr])
        oof_proba[f_val] = hf.predict_proba(Zf_val)
        print(f"  [{vname} HistGB] OOF Fold {f_num}/5 done ({time.time() - ft0:.1f}s)", flush=True)

    print(f"  [{vname} HistGB] 5-Fold OOF CV complete in {time.time() - t_oof:.1f}s", flush=True)
    return {
        "view_idx": view_idx,
        "hgb": hgb,
        "ph_tree": ph_t,
        "pg_tree": pg_t,
    }, oof_proba, te_proba


def _train_bin01_single_view(v_idx, Xv_tr, y_tr, folds_data, Xv_te, gw_vec, hog_i, grid_i, comp_i, seed=42):
    vname = VIEW_NAMES[v_idx]
    t0 = time.time()
    m01_tr = np.isin(y_tr, [0, 1])

    scaler, ph, pg, Z_tr01, Z_te = _fit_transform_split_pca(
        Xv_tr[m01_tr], gw_vec, hog_i, grid_i, comp_i,
        BIN01_PCA_HOG_DIM, BIN01_PCA_GRID_DIM, BIN01_BLOCK_WEIGHTS,
        Xv_te, seed=seed
    )
    svc = SVC(C=12.0, kernel='rbf', gamma='scale', class_weight={0: 1.5, 1: 1.0}, cache_size=400, random_state=seed)
    svc.fit(Z_tr01, y_tr[m01_tr])

    oof_dec = np.zeros(len(y_tr), dtype=np.float64)

    def run_fold(pair):
        f_num, (f_tr, f_val) = pair
        ftr01 = f_tr[np.isin(y_tr[f_tr], [0, 1])]
        _, _, _, Zf_tr, Zf_val = _fit_transform_split_pca(
            Xv_tr[ftr01], gw_vec, hog_i, grid_i, comp_i,
            BIN01_PCA_HOG_DIM, BIN01_PCA_GRID_DIM, BIN01_BLOCK_WEIGHTS,
            Xv_tr[f_val], seed=seed
        )
        m = SVC(C=12.0, kernel='rbf', gamma='scale', class_weight={0: 1.5, 1: 1.0}, cache_size=400, random_state=seed)
        m.fit(Zf_tr, y_tr[ftr01])
        return f_num, f_val, m.decision_function(Zf_val)

    with ThreadPoolExecutor(max_workers=5) as pool:
        for f_num, f_val, dec in pool.map(run_fold, [(i + 1, f) for i, f in enumerate(folds_data)]):
            oof_dec[f_val] = dec

    calibrator = LogisticRegression(class_weight=BIN01_CAL_CW, max_iter=500, random_state=seed)
    calibrator.fit(oof_dec[m01_tr, None], y_tr[m01_tr])

    oof_p01 = np.zeros((len(y_tr), 2), dtype=np.float64)
    for f_tr, f_val in folds_data:
        ftr01 = f_tr[np.isin(y_tr[f_tr], [0, 1])]
        cf = LogisticRegression(class_weight=BIN01_CAL_CW, max_iter=500, random_state=seed)
        cf.fit(oof_dec[ftr01, None], y_tr[ftr01])
        oof_p01[f_val] = cf.predict_proba(oof_dec[f_val, None])

    te_p01 = calibrator.predict_proba(svc.decision_function(Z_te)[:, None])
    print(
        f"  [Bin01 {vname:7s}] {time.time() - t0:.1f}s (SVs={len(svc.support_)}/{m01_tr.sum()}) | "
        f"0/1 OOF Acc={accuracy_score(y_tr[m01_tr], oof_p01[m01_tr].argmax(1))*100:.2f}% | "
        f"C0 F1={f1_score(y_tr[m01_tr], oof_p01[m01_tr].argmax(1), pos_label=0)*100:.2f}%",
        flush=True
    )
    return {
        "scaler": scaler,
        "pca_hog": ph,
        "pca_grid": pg,
        "svc": svc,
        "calibrator": calibrator,
    }, oof_p01, te_p01


def _train_bin01_specialist(X_views_tr, y_tr, train_groups, X_views_te, gw_vec, seed=42):
    print("\n--- Training 3-View Binary '20 vs 30' Inner-Digit Specialist (V_light + V_flat + V_gated) ---", flush=True)
    hog_i, grid_i, comp_i = _get_bin01_indices()
    m01_tr = np.isin(y_tr, [0, 1])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds_data = list(sgkf.split(X_views_tr[0], y_tr, train_groups))

    views_out, oof_list, te_list = [], [], []
    for v_idx in range(len(X_views_tr)):
        bvm, vp_oof, vp_te = _train_bin01_single_view(
            v_idx, X_views_tr[v_idx], y_tr, folds_data, X_views_te[v_idx],
            gw_vec, hog_i, grid_i, comp_i, seed=seed
        )
        views_out.append(bvm)
        oof_list.append(vp_oof)
        te_list.append(vp_te)

    oof_p01 = sum(w * p for w, p in zip(BIN01_VIEW_WEIGHTS, oof_list))
    te_p01 = sum(w * p for w, p in zip(BIN01_VIEW_WEIGHTS, te_list))
    print(
        f"  [Bin01 3-VIEW ] 0/1 OOF Acc={accuracy_score(y_tr[m01_tr], oof_p01[m01_tr].argmax(1))*100:.2f}% | "
        f"C0 F1={f1_score(y_tr[m01_tr], oof_p01[m01_tr].argmax(1), pos_label=0)*100:.2f}%",
        flush=True
    )

    return {
        "alpha": BIN01_ALPHA,
        "view_weights": BIN01_VIEW_WEIGHTS,
        "hog_idx": hog_i,
        "grid_idx": grid_i,
        "comp_idx": comp_i,
        "block_weights": BIN01_BLOCK_WEIGHTS,
        "views": views_out,
    }, oof_p01, te_p01


def _apply_bin01(P5, p_bin, alpha=BIN01_ALPHA):
    out = P5.copy()
    s01 = out[:, 0] + out[:, 1]
    w = alpha * np.clip((s01 - 0.70) / 0.30, 0.0, 1.0)
    out[:, 0] = (1.0 - w) * out[:, 0] + w * (s01 * p_bin[:, 0])
    out[:, 1] = (1.0 - w) * out[:, 1] + w * (s01 * p_bin[:, 1])
    return out


def train_v7_pipeline(features_path=None, test_ratio=0.20, seed=42):
    if features_path is None:
        features_path = PROJECT_ROOT / "features" / "features_v7_aug.npz"

    print("=" * 80, flush=True)
    print("  V8-IN-V7 HYBRID (3 RBF-SVMs + 2 HISTGBs + BINARY 20/30 SPECIALIST)", flush=True)
    print("=" * 80, flush=True)

    t_start = time.time()
    data = np.load(str(features_path))
    X1 = data["features_v1"]
    X2 = data["features_v2"]
    X3 = data["features_v3"]
    y = data["labels"]
    tracks_raw = data["tracks"]
    is_aug = data["is_aug"]

    global_tracks = np.array([f"{y[i]}_{tracks_raw[i]}" for i in range(len(y))])
    total_tracks = len(np.unique(global_tracks))
    print(f"Dataset: {len(y)} samples across {total_tracks} tracks (Clean: {np.sum(is_aug==0)}, Aug/Deg: {np.sum(is_aug==1)}), {X1.shape[1]} dims/view", flush=True)

    train_idx, test_idx = track_aware_train_test_split(X1, y, global_tracks, test_ratio=test_ratio, seed=seed)
    train_tracks = set(global_tracks[train_idx])
    test_tracks = set(global_tracks[test_idx])
    assert len(train_tracks.intersection(test_tracks)) == 0
    print(f"Train Split: {len(train_idx)} samples ({len(train_tracks)} tracks)", flush=True)
    print(f"Test  Split: {len(test_idx)} samples ({len(test_tracks)} tracks) -- 0% track overlap", flush=True)

    gw_vec = build_group_weight_vector()
    y_train = y[train_idx]
    y_test = y[test_idx]
    train_groups = global_tracks[train_idx]
    test_groups = global_tracks[test_idx]
    tr_aug = is_aug[train_idx]
    te_aug = is_aug[test_idx]

    X_views = [X1, X2, X3]
    view_models, oof_svm_ps, te_svm_ps = [], [], []
    for v_idx, Xv in enumerate(X_views):
        vm, oof_p, te_p = _train_single_view(v_idx, Xv[train_idx], y_train, train_groups, Xv[test_idx], gw_vec, seed=seed)
        view_models.append(vm)
        oof_svm_ps.append(oof_p)
        te_svm_ps.append(te_p)

        v_oof_pred = np.argmax(oof_p, axis=1)
        v_te_pred = np.argmax(te_p, axis=1)
        print(
            f"  >> SVM {VIEW_NAMES[v_idx]:7s} | CV All={accuracy_score(y_train, v_oof_pred)*100:.2f}% (wF1={f1_score(y_train, v_oof_pred, average='weighted')*100:.2f}%) "
            f"| Held-Out All={accuracy_score(y_test, v_te_pred)*100:.2f}% (Clean={accuracy_score(y_test[te_aug==0], v_te_pred[te_aug==0])*100:.2f}%, Deg={accuracy_score(y_test[te_aug==1], v_te_pred[te_aug==1])*100:.2f}%)",
            flush=True
        )

    hgb_models, oof_hgb_ps, te_hgb_ps = [], [], []
    for v_idx in HGB_VIEWS:
        hm, oof_hp, te_hp = _train_hgb_view(
            v_idx, view_models[v_idx]["scaler"],
            X_views[v_idx][train_idx], y_train, train_groups, X_views[v_idx][test_idx],
            gw_vec, seed=seed
        )
        hgb_models.append(hm)
        oof_hgb_ps.append(oof_hp)
        te_hgb_ps.append(te_hp)
        print(f"  >> HGB {VIEW_NAMES[v_idx]:7s} | CV All={accuracy_score(y_train, oof_hp.argmax(1))*100:.2f}% | Held-Out All={accuracy_score(y_test, te_hp.argmax(1))*100:.2f}%", flush=True)

    bin01_model, oof_p01, te_p01 = _train_bin01_specialist(
        [Xv[train_idx] for Xv in X_views], y_train, train_groups,
        [Xv[test_idx] for Xv in X_views], gw_vec, seed=seed
    )

    # Combined Hybrid + Bin01 OOF CV
    oof_svm_blend = sum(w * p for w, p in zip(VIEW_WEIGHTS, oof_svm_ps))
    oof_hgb_blend = sum(w * p for w, p in zip(HGB_WEIGHTS, oof_hgb_ps))
    oof_hyb = (1.0 - HGB_BLEND) * oof_svm_blend + HGB_BLEND * oof_hgb_blend
    oof_blend = _apply_bin01(oof_hyb, oof_p01, BIN01_ALPHA)
    y_oof_pred = np.argmax(oof_blend, axis=1)

    print("\n" + "=" * 80, flush=True)
    print("      5-FOLD TRACK-AWARE TRAINING CV RESULTS (ZERO LEAKAGE)", flush=True)
    print("=" * 80, flush=True)
    print(f"  CV All   (N={len(y_train)}): Acc={accuracy_score(y_train, y_oof_pred)*100:.2f}% | Weighted F1={f1_score(y_train, y_oof_pred, average='weighted')*100:.2f}% | Macro F1={f1_score(y_train, y_oof_pred, average='macro')*100:.2f}%", flush=True)
    print(f"  CV Clean (N={np.sum(tr_aug==0)}): Acc={accuracy_score(y_train[tr_aug==0], y_oof_pred[tr_aug==0])*100:.2f}% | Weighted F1={f1_score(y_train[tr_aug==0], y_oof_pred[tr_aug==0], average='weighted')*100:.2f}%", flush=True)
    print(f"  CV Deg   (N={np.sum(tr_aug==1)}): Acc={accuracy_score(y_train[tr_aug==1], y_oof_pred[tr_aug==1])*100:.2f}% | Weighted F1={f1_score(y_train[tr_aug==1], y_oof_pred[tr_aug==1], average='weighted')*100:.2f}%", flush=True)
    print("  CV Confusion Matrix (All):\n", confusion_matrix(y_train, y_oof_pred), flush=True)

    # Combined Hybrid + Bin01 Held-Out Test Tracks
    te_svm_blend = sum(w * p for w, p in zip(VIEW_WEIGHTS, te_svm_ps))
    te_hgb_blend = sum(w * p for w, p in zip(HGB_WEIGHTS, te_hgb_ps))
    te_hyb = (1.0 - HGB_BLEND) * te_svm_blend + HGB_BLEND * te_hgb_blend
    te_blend = _apply_bin01(te_hyb, te_p01, BIN01_ALPHA)
    y_pred = np.argmax(te_blend, axis=1)

    test_acc = accuracy_score(y_test, y_pred) * 100
    weighted_f1 = f1_score(y_test, y_pred, average='weighted') * 100
    macro_f1 = f1_score(y_test, y_pred, average='macro') * 100

    ci_res = cluster_bootstrap_ci(y_test, y_pred, test_groups, n_boot=500, seed=seed)
    ci_low, ci_high = [v * 100.0 for v in ci_res["weighted_f1_ci"]]
    macro_low, macro_high = [v * 100.0 for v in ci_res["macro_f1_ci"]]

    print("\n" + "=" * 80, flush=True)
    print("      HELD-OUT TEST TRACKS EVALUATION (20% TRACK SPLIT, NEVER SEEN IN TRAINING)", flush=True)
    print("=" * 80, flush=True)
    print(f"  >>> TEST ACCURACY:          {test_acc:.2f}%  ({np.sum(y_pred == y_test)}/{len(y_test)} correct)", flush=True)
    print(f"  >>> TEST WEIGHTED F1-SCORE: {weighted_f1:.2f}%  (95% CI: [{ci_low:.2f}%, {ci_high:.2f}%])", flush=True)
    print(f"  >>> TEST MACRO F1-SCORE:    {macro_f1:.2f}%  (95% CI: [{macro_low:.2f}%, {macro_high:.2f}%])", flush=True)
    print(f"  Clean Test Tracks Accuracy:    {accuracy_score(y_test[te_aug==0], y_pred[te_aug==0])*100:.2f}%  (wF1={f1_score(y_test[te_aug==0], y_pred[te_aug==0], average='weighted')*100:.2f}%)", flush=True)
    print(f"  Degraded Test Tracks Accuracy: {accuracy_score(y_test[te_aug==1], y_pred[te_aug==1])*100:.2f}%  (wF1={f1_score(y_test[te_aug==1], y_pred[te_aug==1], average='weighted')*100:.2f}%)", flush=True)
    print("\nDetailed Per-Class Performance (Held-Out All):")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4), flush=True)
    print("Confusion Matrix (Held-Out All):\n", confusion_matrix(y_test, y_pred), flush=True)

    models_v7_dir = PROJECT_ROOT / "models" / "v7"
    models_v7_dir.mkdir(parents=True, exist_ok=True)
    npz_path = models_v7_dir / "model.npz"
    hog_idx, grid_idx, comp_idx = get_split_indices()
    export_multiview_bundle(
        path=str(npz_path),
        view_models=view_models,
        view_weights=VIEW_WEIGHTS,
        hog_idx=hog_idx,
        grid_idx=grid_idx,
        comp_idx=comp_idx,
        block_weights=BLOCK_WEIGHTS,
        group_w=gw_vec,
        hgb_models=hgb_models,
        hgb_weights=HGB_WEIGHTS,
        hgb_blend=HGB_BLEND,
        bin01_model=bin01_model,
    )
    size_mb = npz_path.stat().st_size / 1e6
    size_mib = npz_path.stat().st_size / (1024 * 1024)
    print(f"\n[Export 1] Pickle-free Hybrid+Bin01 NumPy bundle exported to: {npz_path} ({size_mib:.2f} MiB / {size_mb:.2f} MB)", flush=True)

    loaded_np = load_bundle(str(npz_path))
    n_chk = min(300, len(test_idx))
    np_preds = loaded_np.predict([X1[test_idx][:n_chk], X2[test_idx][:n_chk], X3[test_idx][:n_chk]])
    match_rate = np.mean(np_preds == y_pred[:n_chk]) * 100
    print(f"NumPy Hybrid+Bin01 == Sklearn equivalence on {n_chk} held-out samples: {match_rate:.2f}%", flush=True)

    bundle_joblib = {
        "view_models": view_models,
        "hgb_models": hgb_models,
        "bin01_model": bin01_model,
        "view_weights": VIEW_WEIGHTS,
        "hgb_weights": HGB_WEIGHTS,
        "hgb_blend": HGB_BLEND,
        "block_weights": BLOCK_WEIGHTS,
        "group_w": gw_vec,
        "metrics": {
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "accuracy": test_acc,
            "weighted_ci": [ci_low, ci_high],
            "macro_ci": [macro_low, macro_high],
        },
        "test_ratio": test_ratio,
        "seed": seed,
        "version": "v9_hybrid_bin01",
    }
    joblib.dump(bundle_joblib, str(models_v7_dir / "production_model.joblib"))
    print(f"Total training pipeline time: {time.time() - t_start:.1f}s", flush=True)
    return bundle_joblib


if __name__ == "__main__":
    train_v7_pipeline()
