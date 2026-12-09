"""
V7/V8 Multi-View Inference Engine
---------------------------------
- Generates 3 complementary 48x48 preprocessing views (V_light, V_flat, V_gated).
- Extracts 3,404-D classical CV features per view.
- Evaluates view-specialized Split-PCA + RBF-SVM models via pure-NumPy MultiViewBundle.
- Applies Gated Chroma Tight-Crop if an outer border / far background is detected.
- Applies Confidence-Gated Light TTA (+-2px shifts) only on ambiguous images (max_prob < 0.88).
- 100% deterministic, CPU-only, pickle-free.
"""

import cv2
import joblib
import numpy as np
from pathlib import Path

from src.v7.preprocessing_v7 import make_views, view_light, chroma_tight_crop
from src.v7.features_v7 import extract_features_v7
from src.v7.svm_export import load_bundle
from src.v7.eval_harness import group_scale
from src.v7.robust_io import square_pad_or_stretch

DEFAULT_CLASS = 1  # Fallback to majority class on read error


class V7InferenceModel:
    def __init__(self, bundle, is_npz=True):
        self.bundle = bundle
        self.is_npz = is_npz
        self.is_multiview = hasattr(bundle, "n_views")

    def predict_single_view(self, feat_1d: np.ndarray, view_idx: int = 0) -> np.ndarray:
        if self.is_npz:
            if self.is_multiview:
                return self.bundle.predict_view_proba(view_idx, feat_1d.reshape(1, -1))[0]
            return self.bundle.predict_proba(feat_1d.reshape(1, -1))[0]
        else:
            scaler = self.bundle['scaler']
            model = self.bundle['model']
            calibrator = self.bundle.get('calibrator')
            gw = self.bundle.get('group_weights')
            slices = self.bundle.get('group_slices')
            x_sc = scaler.transform(feat_1d.reshape(1, -1))
            if gw and slices:
                x_sc = group_scale(x_sc, slices, gw)
            if calibrator is not None:
                return calibrator.predict_proba(model.decision_function(x_sc))[0]
            dec = model.decision_function(x_sc)[0]
            exp_d = np.exp(dec - np.max(dec))
            return exp_d / np.sum(exp_d)

    def predict_multiview_features(self, feats_list) -> np.ndarray:
        if self.is_npz and self.is_multiview:
            return self.bundle.predict_proba([f.reshape(1, -1) for f in feats_list])[0]
        return self.predict_single_view(feats_list[0], view_idx=0)


def load_model(model_path: str = None) -> V7InferenceModel:
    """Load production model bundle (prefers pickle-free npz)."""
    if model_path is None:
        proj_root = Path(__file__).resolve().parent.parent.parent
        npz_p = proj_root / "models" / "v7" / "model.npz"
        job_p = proj_root / "models" / "production_model.joblib"
        model_path = str(npz_p) if npz_p.exists() else str(job_p)

    if str(model_path).endswith('.npz'):
        return V7InferenceModel(load_bundle(model_path), is_npz=True)
    return V7InferenceModel(joblib.load(model_path), is_npz=False)


def predict_proba(model: V7InferenceModel, bgr: np.ndarray) -> np.ndarray:
    """
    Multi-view calibrated probability prediction with:
      1. 3-view specialized ensemble (V_light, V_flat, V_gated).
      2. Gated Chroma Tight-Crop when an outer margin / small sign is detected.
      3. Confidence-gated 4-shift TTA on V_light when max(p) < 0.88.
    """
    if bgr is None or bgr.size == 0:
        p = np.zeros(5, dtype=np.float32)
        p[DEFAULT_CLASS] = 1.0
        return p

    try:
        v1, v2, v3 = make_views(bgr)
        f1 = extract_features_v7(v1)
        f2 = extract_features_v7(v2)
        f3 = extract_features_v7(v3)

        if model.is_multiview:
            p = model.predict_multiview_features([f1, f2, f3])
        else:
            p_anchor = model.predict_single_view(f1)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if len(bgr.shape) == 3 else bgr
            lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var()) / (float(np.mean(gray)) + 1e-4)
            g = float(1.0 / (1.0 + np.exp(np.clip((lap_var - 4.5) * 0.8, -50.0, 50.0))))
            if g > 0.15:
                p_blur = (p_anchor + model.predict_single_view(f2) + model.predict_single_view(f3)) / 3.0
                p = (1.0 - g) * p_anchor + g * p_blur
            else:
                p = p_anchor

        # Gated Chroma Tight-Crop (handles black borders / far camera crops across all 3 views)
        cropped, did_crop = chroma_tight_crop(bgr)
        if did_crop:
            c_v1, c_v2, c_v3 = make_views(cropped)
            p_crop = model.predict_multiview_features([
                extract_features_v7(c_v1),
                extract_features_v7(c_v2),
                extract_features_v7(c_v3),
            ])
            p = 0.80 * p + 0.20 * p_crop

        # Confidence-Gated Light TTA (+-2px shifts) for ambiguous / degraded samples
        if float(np.max(p)) < 0.88:
            shifts = (
                np.float32([[1, 0, -2], [0, 1, 0]]),
                np.float32([[1, 0,  2], [0, 1, 0]]),
                np.float32([[1, 0,  0], [0, 1, -2]]),
                np.float32([[1, 0,  0], [0, 1,  2]]),
            )
            p_tta = np.zeros(5, dtype=np.float64)
            for M in shifts:
                v_sh = cv2.warpAffine(v1, M, (48, 48), borderMode=cv2.BORDER_REPLICATE)
                p_tta += model.predict_single_view(extract_features_v7(v_sh), view_idx=0)
            p_tta /= 4.0
            p = 0.72 * p + 0.28 * p_tta

        return p / np.sum(p)
    except Exception:
        p = np.zeros(5, dtype=np.float32)
        p[DEFAULT_CLASS] = 1.0
        return p


def predict_class(model: V7InferenceModel, bgr: np.ndarray) -> int:
    """Return predicted class ID (0, 1, 2, 3, or 4)."""
    return int(np.argmax(predict_proba(model, bgr)))
