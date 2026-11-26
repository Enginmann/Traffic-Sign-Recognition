"""
svm_export.py -- remove the #1 silent autograder risk: sklearn/joblib pickle version mismatch.

TRAIN side (any python):      export_bundle(path, scaler, group_w, pca, svc, calibrator)
PREDICT side (numpy only):    b = load_bundle(path);  p = b.predict_proba(X_raw)
No sklearn import is needed at inference time -> requirements.txt shrinks to
numpy + opencv-python-headless (+ scikit-image only if features need it).

Pipeline stored:  x -> (x-mean)/scale -> * group_weights -> [PCA: (x-mu)@Wt] ->
                  RBF-SVC (libsvm one-vs-one voting) -> pairwise decisions ->
                  [multinomial-LR calibrator on decisions] -> probabilities
"""
import numpy as np


def export_bundle(path, scaler, svc, group_w=None, pca=None, calibrator=None, meta=None):
    d = dict(
        mean=scaler.mean_.astype(np.float64), scale=scaler.scale_.astype(np.float64),
        group_w=(np.ones_like(scaler.mean_) if group_w is None else np.asarray(group_w, np.float64)),
        sv=svc.support_vectors_.astype(np.float64), dual=svc.dual_coef_.astype(np.float64),
        intercept=svc.intercept_.astype(np.float64), n_support=svc.n_support_.astype(np.int64),
        gamma=np.float64(svc._gamma), classes=svc.classes_.astype(np.int64),
    )
    if pca is not None:
        d["pca_mean"] = pca.mean_.astype(np.float64)
        d["pca_comp"] = pca.components_.astype(np.float64)
        d["pca_scale"] = (1.0 / np.sqrt(pca.explained_variance_)).astype(np.float64) \
            if getattr(pca, "whiten", False) else np.ones(pca.n_components_)
    if calibrator is not None:
        d["cal_coef"] = calibrator.coef_.astype(np.float64)
        d["cal_b"] = calibrator.intercept_.astype(np.float64)
    np.savez_compressed(path, **d)


class Bundle:
    def __init__(self, z):
        self.z = {k: z[k] for k in z.files}
        self.k = len(self.z["classes"])
        ns = self.z["n_support"]
        self.start = np.concatenate([[0], np.cumsum(ns)])
        self.sv_sq = (self.z["sv"] ** 2).sum(1)

    def transform(self, X):
        z = self.z
        X = (np.atleast_2d(X) - z["mean"]) / z["scale"] * z["group_w"]
        if "pca_comp" in z:
            X = (X - z["pca_mean"]) @ z["pca_comp"].T * z["pca_scale"]
        return X

    def ovo_decisions(self, X):
        z = self.z
        Xt = self.transform(X)
        d2 = (Xt ** 2).sum(1)[:, None] + self.sv_sq[None, :] - 2 * Xt @ z["sv"].T
        K = np.exp(-z["gamma"] * np.maximum(d2, 0))
        k, s, dual = self.k, self.start, z["dual"]
        out, p = np.zeros((len(Xt), k * (k - 1) // 2)), 0
        for i in range(k):
            for j in range(i + 1, k):
                si, sj = slice(s[i], s[i + 1]), slice(s[j], s[j + 1])
                out[:, p] = K[:, si] @ dual[j - 1, si] + K[:, sj] @ dual[i, sj] + z["intercept"][p]
                p += 1
        return out

    def predict(self, X):
        if "cal_coef" in self.z:
            return self.z["classes"][np.argmax(self.predict_proba(X), axis=1)]
        dec = self.ovo_decisions(X)
        votes = np.zeros((len(dec), self.k))
        p = 0
        for i in range(self.k):
            for j in range(i + 1, self.k):
                win_i = dec[:, p] > 0
                votes[win_i, i] += 1; votes[~win_i, j] += 1
                p += 1
        return self.z["classes"][np.argmax(votes, 1)]

    def predict_proba(self, X):
        dec = self.ovo_decisions(X)
        if "cal_coef" in self.z:
            lo = dec @ self.z["cal_coef"].T + self.z["cal_b"]
        else:                                    # fall back: soft votes
            k = self.k; lo = np.zeros((len(dec), k)); p = 0
            for i in range(k):
                for j in range(i + 1, k):
                    lo[:, i] += dec[:, p]; lo[:, j] -= dec[:, p]; p += 1
        lo -= lo.max(1, keepdims=True)
        e = np.exp(lo)
        return e / e.sum(1, keepdims=True)


def load_bundle(path):
    return Bundle(np.load(path, allow_pickle=False))


if __name__ == "__main__":                       # equivalence test vs sklearn
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(m, 1.0, (120, 40)) for m in range(5)])
    y = np.repeat(np.arange(5), 120)
    sc = StandardScaler().fit(X)
    gw = rng.uniform(0.5, 1.5, 40)
    Xs = sc.transform(X) * gw
    pca = PCA(20, whiten=True, random_state=0).fit(Xs)
    Z = pca.transform(Xs)
    svc = SVC(C=12, kernel="rbf", gamma="scale", class_weight={0: 3.5}).fit(Z, y)
    dec = svc.decision_function(Z)
    cal = LogisticRegression(max_iter=2000).fit(
        np.column_stack([svc.decision_function(Z)]), y)
    # NOTE: calibrate on OOF ovo decisions in real training; here we just test plumbing
    import tempfile, os
    p = os.path.join(tempfile.mkdtemp(), "m.npz")
    export_bundle(p, sc, svc, gw, pca, None)
    b = load_bundle(p)
    Xt = X[::7] + rng.normal(0, .3, X[::7].shape)
    ref = svc.predict(pca.transform(sc.transform(Xt) * gw))
    got = b.predict(Xt)
    assert (ref == got).all(), (ref != got).sum()
    print("svm_export OK  (numpy == sklearn on", len(Xt), "samples)")
