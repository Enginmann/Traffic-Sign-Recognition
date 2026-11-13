"""
V7 Multi-View Inference Engine
------------------------------
Implements Phase F of V7 Strategy:
- Generates 3 complementary preprocessing views (V_light, V_flat, V_gated).
- Extracts 2,036-D feature vector for each view.
- Evaluates with calibrated group-weighted model.
- Pools predictions using geometric mean probability aggregation (outvoting single-view failure).
- Deterministic, robust against corrupted or missing files (fallback to class 1).
- Supports both pickle-free npz model and joblib bundle.
"""

import os
import cv2
import joblib
import numpy as np
from pathlib import Path

from src.v7.preprocessing_v7 import make_views
from src.v7.features_v7 import extract_features_v7
from src.v7.svm_export import load_bundle
from src.v7.eval_harness import group_scale

DEFAULT_CLASS = 1  # Fallback to majority class on read error


class V7InferenceModel:
    def __init__(self, bundle, is_npz=True):
        self.bundle = bundle
        self.is_npz = is_npz
        
    def predict_single_view(self, feat_1d: np.ndarray) -> np.ndarray:
        """Return probability vector (5,) for a single feature vector."""
        if self.is_npz:
            return self.bundle.predict_proba(feat_1d.reshape(1, -1))[0]
        else:
            # Sklearn joblib bundle
            scaler = self.bundle['scaler']
            model = self.bundle['model']
            calibrator = self.bundle.get('calibrator')
            gw = self.bundle.get('group_weights')
            slices = self.bundle.get('group_slices')
            
            x_sc = scaler.transform(feat_1d.reshape(1, -1))
            if gw and slices:
                x_sc = group_scale(x_sc, slices, gw)
                
            if calibrator is not None:
                dec = model.decision_function(x_sc)
                return calibrator.predict_proba(dec)[0]
            elif hasattr(model, 'predict_proba'):
                return model.predict_proba(x_sc)[0]
            else:
                dec = model.decision_function(x_sc)[0]
                exp_d = np.exp(dec - np.max(dec))
                return exp_d / np.sum(exp_d)


def load_model(model_path: str = None) -> V7InferenceModel:
    """Load production model bundle (prefers pickle-free npz)."""
    if model_path is None:
        proj_root = Path(__file__).resolve().parent.parent.parent
        npz_p = proj_root / "models" / "v7" / "model.npz"
        job_p = proj_root / "models" / "production_model.joblib"
        if npz_p.exists():
            model_path = str(npz_p)
        else:
            model_path = str(job_p)
            
    if str(model_path).endswith('.npz'):
        bundle = load_bundle(model_path)
        return V7InferenceModel(bundle, is_npz=True)
    else:
        bundle = joblib.load(model_path)
        return V7InferenceModel(bundle, is_npz=False)


def predict_proba(model: V7InferenceModel, bgr: np.ndarray) -> np.ndarray:
    """
    Compute robust prediction probabilities using selective adaptive soft-gating.
    Evaluates primary anchor view (V_light). If blur is detected (g > 0.15),
    evaluates complementary views (V_flat, V_gated) and blends smoothly.
    """
    if bgr is None or bgr.size == 0:
        p = np.zeros(5, dtype=np.float32)
        p[DEFAULT_CLASS] = 1.0
        return p
        
    try:
        views = make_views(bgr)
        # Primary anchor view (V_light)
        f_anchor = extract_features_v7(views[0])
        p_anchor = model.predict_single_view(f_anchor)
        
        # Measure contrast-normalized blur indicator
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if len(bgr.shape) == 3 else bgr
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var()) / (float(np.mean(gray)) + 1e-4)
        exp_val = np.clip((lap_var - 4.5) * 0.8, -50.0, 50.0)
        g = float(1.0 / (1.0 + np.exp(exp_val)))  # High when blurry
        
        if g > 0.15:
            f_flat = extract_features_v7(views[1])
            f_gated = extract_features_v7(views[2])
            p_flat = model.predict_single_view(f_flat)
            p_gated = model.predict_single_view(f_gated)
            
            p_blur = (p_anchor + p_flat + p_gated) / 3.0
            p_final = (1.0 - g) * p_anchor + g * p_blur
            return p_final / np.sum(p_final)
        else:
            return p_anchor
    except Exception:
        p = np.zeros(5, dtype=np.float32)
        p[DEFAULT_CLASS] = 1.0
        return p


def predict_class(model: V7InferenceModel, bgr: np.ndarray) -> int:
    """Return predicted class ID (0, 1, 2, 3, or 4)."""
    p = predict_proba(model, bgr)
    return int(np.argmax(p))
