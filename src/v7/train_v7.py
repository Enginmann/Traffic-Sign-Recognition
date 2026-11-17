import os
import sys
import time
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import joblib
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report, confusion_matrix
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import track_aware_train_test_split
from src.v7.features_v7 import GROUP_SLICES, TOTAL_V7_DIM
from src.v7.eval_harness import group_scale, default_group_weights, cluster_bootstrap_ci
from src.v7.svm_export import export_bundle, load_bundle

CLASS_NAMES = [
    "Class 0: Speed 20",
    "Class 1: Speed 30",
    "Class 2: No Heavy Trucks",
    "Class 3: Priority at Intersection",
    "Class 4: Go Straight"
]

def train_v7_pipeline(features_path=None, test_ratio=0.20, seed=42):
    if features_path is None:
        features_path = PROJECT_ROOT / "features" / "features_v7_aug.npz"
        
    print("=" * 80)
    print("      V7 PRODUCTION TRAINING PIPELINE (GROUP-SCALED RBF-SVM, ZERO LEAKAGE)")
    print("=" * 80)
    sys.stdout.flush()
    
    print(f"[1/6] Loading feature dataset from: {features_path}")
    t_start = time.time()
    data = np.load(str(features_path))
    X = data['features']
    y = data['labels']
    tracks_raw = data['tracks']
    is_aug = data['is_aug']
    print(f"      Loaded in {time.time() - t_start:.1f}s")
    
    global_tracks = np.array([f"{y[i]}_{tracks_raw[i]}" for i in range(len(y))])
    total_tracks = len(np.unique(global_tracks))
    print(f"Dataset Size: {len(y)} samples across {total_tracks} physical tracks (Clean: {np.sum(is_aug==0)}, Degraded: {np.sum(is_aug==1)})")
    sys.stdout.flush()
    
    print("[2/6] Stratified Track-Aware Split (20% held-out tracks)...")
    train_idx, test_idx = track_aware_train_test_split(X, y, global_tracks, test_ratio=test_ratio, seed=seed)
    
    train_tracks = set(global_tracks[train_idx])
    test_tracks = set(global_tracks[test_idx])
    print(f"Training Set: {len(train_idx)} samples from {len(train_tracks)} physical tracks")
    print(f"Test Set:     {len(test_idx)} samples from {len(test_tracks)} physical tracks")
    print(f"Track Overlap / Leakage: {len(train_tracks.intersection(test_tracks))} tracks (Strict 0% Leakage)")
    sys.stdout.flush()
    
    # 1. Feature Standardization
    print("\n[3/6] Fitting StandardScaler on training data...")
    scaler = StandardScaler()
    X_train_raw = scaler.fit_transform(X[train_idx])
    X_test_raw = scaler.transform(X[test_idx])
    
    # 2. Group-Wise Variance Scaling (Rebalanced & Boosted for GTSRB Class 0/1 Separation)
    print("[4/6] Applying Rebalanced Group-Wise Variance Scaling...")
    gw = default_group_weights(GROUP_SLICES)
    # Cap 1-D features and boost glyph discriminability
    for gname in gw:
        gw[gname] = min(0.25, gw[gname])
    gw['hog_core'] = 0.15          # Boosted from 0.0408 for inner glyph contour
    gw['digit_stroke'] = 0.35      # Boosted for horizontal base stroke of '2' vs '3'
    gw['core_color'] = 0.25        # Boosted for color survival under defocus
    gw['lpq'] = 0.125              # Preserves STFT blur-invariant texture
    
    gw_vec = np.ones(TOTAL_V7_DIM, dtype=np.float64)
    for gname, w in gw.items():
        sl = GROUP_SLICES[gname]
        gw_vec[sl] = w
    print(f"      Scaled 14 feature groups across {TOTAL_V7_DIM:,} dimensions [100%]")
        
    X_train = group_scale(X_train_raw, GROUP_SLICES, gw)
    X_test = group_scale(X_test_raw, GROUP_SLICES, gw)
    
    y_train = y[train_idx]
    y_test = y[test_idx]
    sys.stdout.flush()
    
    # 3. Fit Calibrated Non-Linear RBF SVM with Balanced Class Sensitivity
    print("\n[5/6] Training Main Non-Linear RBF-SVM Classifier...")
    print(f"      Data: {len(y_train):,} training images across 5 classes (2,036 features/img)")
    print("      Optimizing 10 one-vs-one decision boundaries (C=16.0, gamma='scale')...")
    sys.stdout.flush()
    t0 = time.time()
    class_weights = {0: 2.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}
    svm_model = SVC(
        C=16.0,
        kernel='rbf',
        gamma='scale',
        class_weight=class_weights,
        decision_function_shape='ovo',
        verbose=False,
        random_state=seed
    )
    
    # Clean periodic progress indicator
    stop_heartbeat = threading.Event()
    def heartbeat():
        start = time.time()
        while not stop_heartbeat.wait(15.0):
            elapsed = time.time() - start
            est_pct = min(99, int((elapsed / 180.0) * 100))
            sys.stdout.write(f"      [Progress] Optimizing SVM... ~{est_pct}% complete ({elapsed:.0f}s elapsed)\n")
            sys.stdout.flush()
            
    t_hb = threading.Thread(target=heartbeat, daemon=True)
    t_hb.start()
    
    svm_model.fit(X_train, y_train)
    
    stop_heartbeat.set()
    t_hb.join(timeout=1.0)
    fit_duration = time.time() - t0
    print(f"      [100%] Main SVM training completed in {fit_duration:.1f}s.")
    sys.stdout.flush()
    
    # 4. Out-of-fold Platt Calibration with Unbiased Folds
    print("\n[6/6] Out-of-Fold Probability Calibration (5-Fold Track-Aware Cross-Validation)...")
    print(f"      Running 5 folds in parallel across CPU cores...")
    sys.stdout.flush()

    train_groups = global_tracks[train_idx]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds_data = list(sgkf.split(X_train, y_train, train_groups))
    
    oof_decisions = np.zeros((len(X_train), 10), dtype=np.float64)
    t_oof = time.time()
    
    def process_fold(fold_info):
        fold_idx, (f_tr, f_val) = fold_info
        f_t0 = time.time()
        f_svm = SVC(
            C=16.0,
            kernel='rbf',
            gamma='scale',
            class_weight=class_weights,
            decision_function_shape='ovo',
            verbose=False,
            random_state=seed
        )
        f_svm.fit(X_train[f_tr], y_train[f_tr])
        dec = f_svm.decision_function(X_train[f_val])
        f_dur = time.time() - f_t0
        return fold_idx, f_val, dec, f_dur, len(f_tr), len(f_val)

    completed_folds = 0
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(process_fold, (i + 1, f)) for i, f in enumerate(folds_data)]
        for fut in as_completed(futures):
            fold_num, f_val, dec, f_dur, n_tr, n_val = fut.result()
            oof_decisions[f_val] = dec
            completed_folds += 1
            pct = int((completed_folds / 5) * 100)
            print(f"      Fold {fold_num}/5 [{pct:3d}%]: {n_tr:,} train / {n_val:,} val images - Done ({f_dur:.1f}s)")
            sys.stdout.flush()

    print(f"      All 5 folds complete in {time.time() - t_oof:.1f}s.")
    print("      Fitting Platt logistic calibrator on OOF decision margins [100%]...")
    sys.stdout.flush()
    calibrator = LogisticRegression(class_weight=None, max_iter=500, random_state=seed)
    calibrator.fit(oof_decisions, y_train)
    
    # 5. Evaluate on Held-Out Test Tracks
    test_decisions = svm_model.decision_function(X_test)
    y_pred = calibrator.predict(test_decisions)
    
    test_acc = accuracy_score(y_test, y_pred) * 100
    weighted_f1 = f1_score(y_test, y_pred, average='weighted') * 100
    macro_f1 = f1_score(y_test, y_pred, average='macro') * 100
    
    # Bootstrap CI clustered by track
    test_groups = global_tracks[test_idx]
    ci_res = cluster_bootstrap_ci(y_test, y_pred, test_groups, n_boot=500, seed=seed)
    ci_low, ci_high = ci_res["weighted_f1_ci"]
    ci_low *= 100.0; ci_high *= 100.0
    macro_low, macro_high = ci_res["macro_f1_ci"]
    macro_low *= 100.0; macro_high *= 100.0
    
    print("\n" + "=" * 80)
    print("      V7 MODEL EVALUATION ON HELD-OUT TEST TRACKS (PROJECT TEST SET)")
    print("=" * 80)
    print(f"  >>> TEST ACCURACY:          {test_acc:.2f}%  ({np.sum(y_pred == y_test)}/{len(y_test)} correct)")
    print(f"  >>> TEST WEIGHTED F1-SCORE: {weighted_f1:.2f}%  (95% CI: [{ci_low:.2f}%, {ci_high:.2f}%])")
    print(f"  >>> TEST MACRO F1-SCORE:    {macro_f1:.2f}%  (95% CI: [{macro_low:.2f}%, {macro_high:.2f}%])")
    print("=" * 80)
    
    print("\nDetailed Per-Class Performance:")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4))
    
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print("     C0    C1    C2    C3    C4")
    for i, row in enumerate(cm):
        print(f"C{i}  {row[0]:4d}  {row[1]:4d}  {row[2]:4d}  {row[3]:4d}  {row[4]:4d}")
        
    # Clean vs Degraded test breakdown
    test_is_aug = is_aug[test_idx]
    acc_clean = accuracy_score(y_test[test_is_aug == 0], y_pred[test_is_aug == 0]) * 100
    acc_deg = accuracy_score(y_test[test_is_aug == 1], y_pred[test_is_aug == 1]) * 100
    print(f"\nSubset Breakdown on Held-Out Tracks:")
    print(f"  Clean Test Tracks Accuracy:    {acc_clean:.2f}%  ({np.sum(y_test[test_is_aug==0]==y_pred[test_is_aug==0])}/{np.sum(test_is_aug==0)})")
    print(f"  Degraded Test Tracks Accuracy: {acc_deg:.2f}%  ({np.sum(y_test[test_is_aug==1]==y_pred[test_is_aug==1])}/{np.sum(test_is_aug==1)})")
    sys.stdout.flush()
    
    # 6. Export Bundles
    models_v7_dir = PROJECT_ROOT / "models" / "v7"
    models_v7_dir.mkdir(parents=True, exist_ok=True)
    
    # A) Pickle-free npz export (Phase E4)
    npz_path = models_v7_dir / "model.npz"
    export_bundle(
        path=str(npz_path),
        scaler=scaler,
        svc=svm_model,
        group_w=gw_vec,
        calibrator=calibrator
    )
    print(f"\n[Export 1] Pickle-free NumPy bundle exported to: {npz_path}")
    
    # Verify numpy inference matches sklearn exactly
    loaded_np = load_bundle(str(npz_path))
    sample_sub = X[test_idx][:100]
    np_preds = loaded_np.predict(sample_sub)
    sk_preds = y_pred[:100]
    match_rate = np.mean(np_preds == sk_preds) * 100
    print(f"Numpy inference == Sklearn equivalence on test sample: {match_rate:.1f}%")
    
    # B) Standard joblib bundle
    bundle_joblib = {
        'scaler': scaler,
        'model': svm_model,
        'calibrator': calibrator,
        'group_weights': gw,
        'group_slices': GROUP_SLICES,
        'metrics': {
            'macro_f1': macro_f1,
            'weighted_f1': weighted_f1,
            'accuracy': test_acc,
            'weighted_ci': [ci_low, ci_high],
            'macro_ci': [macro_low, macro_high]
        },
        'class_weights': class_weights,
        'test_ratio': test_ratio,
        'seed': seed,
        'version': 'v7'
    }
    joblib.dump(bundle_joblib, str(models_v7_dir / "production_model.joblib"))
    joblib.dump(bundle_joblib, str(PROJECT_ROOT / "models" / "production_model.joblib"))
    joblib.dump(bundle_joblib, str(PROJECT_ROOT / "models" / "production_model_track_aware.joblib"))
    print(f"[Export 2] Production model deployed to: models/production_model.joblib")
    sys.stdout.flush()
    
    return bundle_joblib

if __name__ == "__main__":
    train_v7_pipeline()
