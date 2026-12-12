"""
V10 classifier: a two-stage RBF-SVM.

    stage 1 (5 classes)  : general features (shape + colour + thumbnail + LPQ)  -> class 0..4
    stage 2 (20 vs 30)   : ONLY if stage 1 says "speed limit": digit features only
                           (signed HOG + Haar + DoG HOG)                        -> 0 or 1

One SVM stage = column selection -> StandardScaler -> group weights -> PCA -> RBF-SVC
  * StandardScaler : groups live on different scales (HOG ~0..0.3, colour fractions 0..1).
  * group weights  : after scaling every dimension has variance 1, so a group's share of the
                     RBF distance would be proportional to its number of dimensions (HOG has
                     1,764 dims, colour 60). Group g is multiplied by sqrt(w_g / d_g) so its
                     share of the squared distance is exactly w_g.
  * PCA            : removes the redundancy between neighbouring HOG cells; unsupervised (no
                     labels -> cannot overfit the classes); 5-10x faster SVM, small model file.
  * RBF-SVC        : maximum-margin classifier with a smooth non-linear boundary
                     (C = margin/error trade-off, gamma='scale' = kernel width from the data).
                     class_weight='balanced' compensates Speed 20 having 10x fewer images.
"""
import os
import sys
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from src.v10.features import GROUP_SLICES, extract          # noqa: E402
from src.v10.preprocess import preprocess                   # noqa: E402

DEFAULT_CLASS = 1
MODEL_PATH = os.path.join(ROOT, "models", "v10", "model.joblib")


def columns_and_weights(groups, weights):
    cols, w = [], []
    tot = sum(weights[g] for g in groups)
    for g in groups:
        sl = GROUP_SLICES[g]
        d = sl.stop - sl.start
        cols.append(np.arange(sl.start, sl.stop))
        w.append(np.full(d, np.sqrt(weights[g] / tot / d), np.float32))
    return np.concatenate(cols), np.concatenate(w)


class Stage:
    """column selection -> scaler -> group weights -> PCA -> RBF-SVM."""

    def __init__(self, groups, weights, n_pca=200, C=10.0, gamma="scale"):
        self.groups, self.weights = tuple(groups), dict(weights)
        self.n_pca, self.C, self.gamma = n_pca, C, gamma

    def fit(self, X, y):
        self.cols, self.gw = columns_and_weights(self.groups, self.weights)
        Z = np.asarray(X[:, self.cols], dtype=np.float32)
        self.scaler = StandardScaler().fit(Z)
        Z = self.scaler.transform(Z).astype(np.float32) * self.gw
        self.pca = PCA(self.n_pca, random_state=0, svd_solver="randomized").fit(Z)
        self.svm = SVC(C=self.C, kernel="rbf", gamma=self.gamma, class_weight="balanced",
                       cache_size=1000).fit(self.pca.transform(Z), y)
        return self

    def transform(self, X):
        Z = self.scaler.transform(np.atleast_2d(X)[:, self.cols]).astype(np.float32) * self.gw
        return self.pca.transform(Z)

    def decision(self, X):
        return self.svm.decision_function(self.transform(X))


class TwoStageModel:
    """speed: the speed-limit classes handled by the digit specialist (default Speed 20, 30).
    2 speed classes -> output the 2nd one (Speed 30) when the specialist decision > t;
    t < 0 encodes the real class prior (Speed 30 is 12x more frequent than Speed 20).
    3+ speed classes (2-hour task, e.g. a new Speed 50 folder) -> argmax of the specialist.
    tri: second specialist for the two red-bordered triangles, 3 (Priority) vs 6 (Uneven Road).
    They differ only in the inner symbol (tall arrow / two low bumps), like 20 vs 30."""

    def __init__(self, main, spec, t=-0.5, speed=(0, 1), tri=None):
        self.main, self.spec, self.t, self.speed = main, spec, t, tuple(speed)
        self.tri = tri
        self.classes_ = main.svm.classes_

    def predict(self, F):
        F = np.atleast_2d(F)
        c = self.classes_[self.main.decision(F).argmax(1)].astype(int)
        if self.spec is not None:
            is_speed = np.isin(c, self.speed)
            if is_speed.any():
                ds = self.spec.decision(F[is_speed])
                sc = self.spec.svm.classes_
                c[is_speed] = np.where(ds > self.t, sc[1], sc[0]) if ds.ndim == 1 else sc[ds.argmax(1)]
        tri = getattr(self, "tri", None)           # None in a Phase 1 model file
        if tri is not None:
            is_tri = np.isin(c, tri.svm.classes_)
            if is_tri.any():
                tc = tri.svm.classes_
                c[is_tri] = np.where(tri.decision(F[is_tri]) > 0, tc[1], tc[0])
        return c


class Predictor:
    """raw image -> preprocess -> features -> two-stage SVM. Never raises."""

    def __init__(self, model):
        self.model = model

    def predict(self, img):
        try:
            return int(self.model.predict(extract(preprocess(img)))[0])
        except Exception:
            return DEFAULT_CLASS


def load_model(path=MODEL_PATH):
    import joblib
    # A model file trained before the code moved from src/v9 to src/v10 names its classes
    # "src.v9.model.*": point that name at this module so the file can be loaded.
    this = sys.modules[__name__]
    sys.modules.setdefault("src.v9", sys.modules["src.v10"])
    sys.modules.setdefault("src.v9.model", this)
    model = joblib.load(path)
    # Such a file also stores column positions of the old, longer feature vector: recompute
    # them from the group names (no change for a model trained with the current code).
    for stage in (model.main, model.spec, getattr(model, "tri", None)):
        if stage is not None:
            stage.cols = columns_and_weights(stage.groups, stage.weights)[0]
    return Predictor(model)
