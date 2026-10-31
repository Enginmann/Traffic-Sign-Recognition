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
    Compute robust multi-view prediction probabilities using geometric mean pooling.
    """
    if bgr is None or bgr.size == 0:
        p = np.zeros(5, dtype=np.float32)
        p[DEFAULT_CLASS] = 1.0
        return p
        
    try:
        views = make_views(bgr)
        probs = []
        for v in views:
            f = extract_features_v7(v)
            pv = model.predict_single_view(f)
            probs.append(pv)
            
        probs = np.array(probs, dtype=np.float32)
        # Geometric mean across views
        log_p = np.mean(np.log(probs + 1e-6), axis=0)
        p = np.exp(log_p - np.max(log_p))
        return p / np.sum(p)
    except Exception:
        p = np.zeros(5, dtype=np.float32)
        p[DEFAULT_CLASS] = 1.0
        return p


def predict_class(model: V7InferenceModel, bgr: np.ndarray) -> int:
    """Return predicted class ID (0, 1, 2, 3, or 4)."""
    p = predict_proba(model, bgr)
    return int(np.argmax(p))
