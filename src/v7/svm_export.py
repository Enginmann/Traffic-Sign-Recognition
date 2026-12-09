"""
svm_export.py -- Pickle-free pure NumPy export & inference for V7/V8 models.

Supports:
  1. Legacy single-view Bundle (backward compatible).
  2. MultiViewBundle: 3 view-specialized Split-PCA + L2-normalized RBF-SVM models
     with per-view OOF Platt logistic calibrators, PLUS optional pure-NumPy
     HistGradientBoosting tree ensembles (zero pickle, exact sklearn match).
"""
import numpy as np


def _l2_normalize(X: np.ndarray) -> np.ndarray:
    X = np.atleast_2d(X).astype(np.float64)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return np.divide(X, np.where(norms > 0.0, norms, 1.0))


def _pack_histgb(hgb, ph_tree, pg_tree, view_idx: int, prefix: str) -> dict:
    """Pack a sklearn HistGradientBoostingClassifier + its PCA reducers into flat NumPy arrays."""
    base = hgb._baseline_prediction.ravel().astype(np.float64)
    n_iters = len(hgb._predictors)
    n_classes = len(base)
    tree_starts = []
    vals, feats, threshs, lefts, rights, is_leafs = [], [], [], [], [], []
    offset = 0
    for it in range(n_iters):
        for c in range(n_classes):
            nodes = hgb._predictors[it][c].nodes
            tree_starts.append(offset)
            vals.append(nodes["value"])
            feats.append(nodes["feature_idx"])
            threshs.append(nodes["num_threshold"])
            lefts.append(nodes["left"].astype(np.int32) + offset)
            rights.append(nodes["right"].astype(np.int32) + offset)
            is_leafs.append(nodes["is_leaf"])
            offset += len(nodes)
    return {
        f"{prefix}view_idx": np.array([view_idx], dtype=np.int64),
        f"{prefix}ph_mean": ph_tree.mean_.astype(np.float64),
        f"{prefix}ph_comp": ph_tree.components_.astype(np.float32),
        f"{prefix}pg_mean": pg_tree.mean_.astype(np.float64),
        f"{prefix}pg_comp": pg_tree.components_.astype(np.float32),
        f"{prefix}base": base,
        f"{prefix}starts": np.array(tree_starts, dtype=np.int32),
        f"{prefix}vals": np.concatenate(vals).astype(np.float32),
        f"{prefix}feats": np.concatenate(feats).astype(np.int16),
        f"{prefix}threshs": np.concatenate(threshs).astype(np.float32),
        f"{prefix}lefts": np.concatenate(lefts).astype(np.int32),
        f"{prefix}rights": np.concatenate(rights).astype(np.int32),
        f"{prefix}is_leaf": np.concatenate(is_leafs).astype(np.uint8),
    }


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


def export_multiview_bundle(
    path, view_models, view_weights, hog_idx, grid_idx, comp_idx,
    block_weights, group_w=None, hgb_models=None, hgb_weights=None, hgb_blend=0.16,
    bin01_model=None
):
    """
    Export 3 view-specialized RBF-SVM models + optional pure-NumPy HistGB models
    + optional Binary 0-vs-1 Specialist RBF-SVM into one compressed pickle-free .npz archive.
    """
    n_feat = len(view_models[0]["scaler"].mean_)
    d = dict(
        is_multiview=np.array([1], dtype=np.int64),
        n_views=np.array([len(view_models)], dtype=np.int64),
        view_weights=np.asarray(view_weights, dtype=np.float64),
        hog_idx=np.asarray(hog_idx, dtype=np.int64),
        grid_idx=np.asarray(grid_idx, dtype=np.int64),
        comp_idx=np.asarray(comp_idx, dtype=np.int64),
        block_weights=np.asarray(block_weights, dtype=np.float64),
        group_w=(np.ones(n_feat, dtype=np.float64) if group_w is None else np.asarray(group_w, dtype=np.float64)),
    )
    for i, vm in enumerate(view_models):
        p = f"v{i}_"
        sc = vm["scaler"]; ph = vm["pca_hog"]; pg = vm["pca_grid"]
        svc = vm["svc"]; cal = vm["calibrator"]
        d[p + "mean"] = sc.mean_.astype(np.float64)
        d[p + "scale"] = np.where(sc.scale_ > 0.0, sc.scale_, 1.0).astype(np.float64)
        d[p + "ph_mean"] = ph.mean_.astype(np.float64)
        d[p + "ph_comp"] = ph.components_.astype(np.float32)
        d[p + "pg_mean"] = pg.mean_.astype(np.float64)
        d[p + "pg_comp"] = pg.components_.astype(np.float32)
        d[p + "sv"] = svc.support_vectors_.astype(np.float16)
        d[p + "dual"] = svc.dual_coef_.astype(np.float64)
        d[p + "intercept"] = svc.intercept_.astype(np.float64)
        d[p + "n_support"] = svc.n_support_.astype(np.int64)
        d[p + "gamma"] = np.float64(svc._gamma)
        d[p + "classes"] = svc.classes_.astype(np.int64)
        d[p + "cal_coef"] = cal.coef_.astype(np.float64)
        d[p + "cal_b"] = cal.intercept_.astype(np.float64)

    if hgb_models:
        d["n_hgb"] = np.array([len(hgb_models)], dtype=np.int64)
        d["hgb_weights"] = np.asarray(hgb_weights, dtype=np.float64)
        d["hgb_blend"] = np.array([hgb_blend], dtype=np.float64)
        for j, hm in enumerate(hgb_models):
            d.update(_pack_histgb(hm["hgb"], hm["ph_tree"], hm["pg_tree"], hm["view_idx"], f"h{j}_"))

    if bin01_model is not None:
        bm = bin01_model
        d["has_bin01"] = np.array([1], dtype=np.int64)
        d["b01_alpha"] = np.array([bm["alpha"]], dtype=np.float64)
        d["b01_hog_idx"] = np.asarray(bm["hog_idx"], dtype=np.int64)
        d["b01_grid_idx"] = np.asarray(bm["grid_idx"], dtype=np.int64)
        d["b01_comp_idx"] = np.asarray(bm["comp_idx"], dtype=np.int64)
        d["b01_bw"] = np.asarray(bm["block_weights"], dtype=np.float64)
        b_views = bm["views"] if "views" in bm else [bm]
        b_vw = bm["view_weights"] if "view_weights" in bm else np.ones(len(b_views), dtype=np.float64) / len(b_views)
        d["b01_n_views"] = np.array([len(b_views)], dtype=np.int64)
        d["b01_view_weights"] = np.asarray(b_vw, dtype=np.float64)
        for bi, bvm in enumerate(b_views):
            bp = f"b01_v{bi}_"
            d[bp + "mean"] = bvm["scaler"].mean_.astype(np.float64)
            d[bp + "scale"] = np.where(bvm["scaler"].scale_ > 0.0, bvm["scaler"].scale_, 1.0).astype(np.float64)
            d[bp + "ph_mean"] = bvm["pca_hog"].mean_.astype(np.float64)
            d[bp + "ph_comp"] = bvm["pca_hog"].components_.astype(np.float32)
            d[bp + "pg_mean"] = bvm["pca_grid"].mean_.astype(np.float64)
            d[bp + "pg_comp"] = bvm["pca_grid"].components_.astype(np.float32)
            d[bp + "sv"] = bvm["svc"].support_vectors_.astype(np.float16)
            d[bp + "dual"] = bvm["svc"].dual_coef_[0].astype(np.float64)
            d[bp + "intercept"] = np.float64(bvm["svc"].intercept_[0])
            d[bp + "gamma"] = np.float64(bvm["svc"]._gamma)
            d[bp + "cal_coef"] = np.float64(bvm["calibrator"].coef_[0, 0])
            d[bp + "cal_b"] = np.float64(bvm["calibrator"].intercept_[0])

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
        else:
            k = self.k; lo = np.zeros((len(dec), k)); p = 0
            for i in range(k):
                for j in range(i + 1, k):
                    lo[:, i] += dec[:, p]; lo[:, j] -= dec[:, p]; p += 1
        lo -= lo.max(1, keepdims=True)
        e = np.exp(lo)
        return e / e.sum(1, keepdims=True)


class MultiViewBundle:
    """Pure-NumPy inference bundle for 3 view-specialized RBF-SVMs + HistGB trees."""

    def __init__(self, z):
        self.z = {k: z[k] for k in z.files}
        self.n_views = int(self.z["n_views"][0])
        self.view_weights = self.z["view_weights"]
        self.hog_idx = self.z["hog_idx"]
        self.grid_idx = self.z["grid_idx"]
        self.comp_idx = self.z["comp_idx"]
        self.block_weights = self.z["block_weights"]
        self.group_w = self.z["group_w"] if "group_w" in self.z else 1.0
        self.classes = self.z["v0_classes"]
        self.k = len(self.classes)
        self.views = []
        for i in range(self.n_views):
            p = f"v{i}_"
            sv = self.z[p + "sv"].astype(np.float64)
            ns = self.z[p + "n_support"]
            self.views.append({
                "mean": self.z[p + "mean"],
                "scale": self.z[p + "scale"],
                "ph_mean": self.z[p + "ph_mean"],
                "ph_comp_T": self.z[p + "ph_comp"].astype(np.float64).T,
                "pg_mean": self.z[p + "pg_mean"],
                "pg_comp_T": self.z[p + "pg_comp"].astype(np.float64).T,
                "sv": sv,
                "sv_T": sv.T,
                "sv_sq": (sv ** 2).sum(1),
                "dual": self.z[p + "dual"],
                "intercept": self.z[p + "intercept"],
                "start": np.concatenate([[0], np.cumsum(ns)]),
                "gamma": float(self.z[p + "gamma"]),
                "cal_coef_T": self.z[p + "cal_coef"].T,
                "cal_b": self.z[p + "cal_b"],
            })

        self.hgbs = []
        self.hgb_by_view = {}
        self.hgb_blend = float(self.z["hgb_blend"][0]) if "hgb_blend" in self.z else 0.0
        self.hgb_weights = self.z["hgb_weights"] if "hgb_weights" in self.z else np.array([])
        n_hgb = int(self.z["n_hgb"][0]) if "n_hgb" in self.z else 0
        for j in range(n_hgb):
            p = f"h{j}_"
            v_idx = int(self.z[p + "view_idx"][0])
            h_dict = {
                "view_idx": v_idx,
                "ph_mean": self.z[p + "ph_mean"],
                "ph_comp_T": self.z[p + "ph_comp"].astype(np.float64).T,
                "pg_mean": self.z[p + "pg_mean"],
                "pg_comp_T": self.z[p + "pg_comp"].astype(np.float64).T,
                "base": self.z[p + "base"],
                "starts": self.z[p + "starts"],
                "vals": self.z[p + "vals"].astype(np.float64),
                "feats": self.z[p + "feats"],
                "threshs": self.z[p + "threshs"].astype(np.float64),
                "lefts": self.z[p + "lefts"],
                "rights": self.z[p + "rights"],
                "is_leaf": self.z[p + "is_leaf"],
            }
            self.hgbs.append(h_dict)
            self.hgb_by_view[v_idx] = h_dict

        self.has_bin01 = ("has_bin01" in self.z) and (int(self.z["has_bin01"][0]) == 1)
        if self.has_bin01:
            self.b01_meta = {
                "alpha": float(self.z["b01_alpha"][0]),
                "hog_idx": self.z["b01_hog_idx"],
                "grid_idx": self.z["b01_grid_idx"],
                "comp_idx": self.z["b01_comp_idx"],
                "bw": self.z["b01_bw"],
            }
            n_b01 = int(self.z["b01_n_views"][0]) if "b01_n_views" in self.z else 1
            self.b01_view_weights = (
                self.z["b01_view_weights"] if "b01_view_weights" in self.z
                else np.ones(n_b01, dtype=np.float64) / n_b01
            )
            self.b01_views = []
            for bi in range(n_b01):
                bp = f"b01_v{bi}_" if f"b01_v{bi}_sv" in self.z else "b01_"
                b_sv = self.z[bp + "sv"].astype(np.float64)
                self.b01_views.append({
                    "mean": self.z[bp + "mean"],
                    "scale": self.z[bp + "scale"],
                    "ph_mean": self.z[bp + "ph_mean"],
                    "ph_comp_T": self.z[bp + "ph_comp"].astype(np.float64).T,
                    "pg_mean": self.z[bp + "pg_mean"],
                    "pg_comp_T": self.z[bp + "pg_comp"].astype(np.float64).T,
                    "sv_T": b_sv.T,
                    "sv_sq": (b_sv ** 2).sum(1),
                    "dual": self.z[bp + "dual"],
                    "intercept": float(self.z[bp + "intercept"]),
                    "gamma": float(self.z[bp + "gamma"]),
                    "cal_coef": float(self.z[bp + "cal_coef"]),
                    "cal_b": float(self.z[bp + "cal_b"]),
                })

    def _transform_view(self, v, X):
        Xs = ((np.atleast_2d(X).astype(np.float64) - v["mean"]) / v["scale"]) * self.group_w
        wh, wg, wc = self.block_weights
        Ah = _l2_normalize((_l2_normalize(Xs[:, self.hog_idx]) - v["ph_mean"]) @ v["ph_comp_T"]) * wh
        Ag = _l2_normalize((_l2_normalize(Xs[:, self.grid_idx]) - v["pg_mean"]) @ v["pg_comp_T"]) * wg
        Ac = _l2_normalize(Xs[:, self.comp_idx]) * wc
        return _l2_normalize(np.hstack([Ah, Ag, Ac]))

    def _predict_svm_view_proba(self, view_idx: int, X: np.ndarray) -> np.ndarray:
        v = self.views[view_idx]
        Xt = self._transform_view(v, X)
        d2 = (Xt ** 2).sum(1)[:, None] + v["sv_sq"][None, :] - 2.0 * (Xt @ v["sv_T"])
        K = np.exp(-v["gamma"] * np.maximum(d2, 0.0))
        k, s, dual = self.k, v["start"], v["dual"]
        dec = np.zeros((len(Xt), k * (k - 1) // 2), dtype=np.float64)
        p = 0
        for i in range(k):
            for j in range(i + 1, k):
                si, sj = slice(s[i], s[i + 1]), slice(s[j], s[j + 1])
                dec[:, p] = K[:, si] @ dual[j - 1, si] + K[:, sj] @ dual[i, sj] + v["intercept"][p]
                p += 1
        lo = dec @ v["cal_coef_T"] + v["cal_b"]
        lo -= lo.max(1, keepdims=True)
        e = np.exp(lo)
        return e / e.sum(1, keepdims=True)

    def _predict_hgb_proba(self, h_dict, X: np.ndarray) -> np.ndarray:
        v = self.views[h_dict["view_idx"]]
        Xs = ((np.atleast_2d(X).astype(np.float64) - v["mean"]) / v["scale"]) * self.group_w
        Ah = (_l2_normalize(Xs[:, self.hog_idx]) - h_dict["ph_mean"]) @ h_dict["ph_comp_T"]
        Ag = (_l2_normalize(Xs[:, self.grid_idx]) - h_dict["pg_mean"]) @ h_dict["pg_comp_T"]
        Zt = np.hstack([Ah, Ag, Xs[:, self.comp_idx]])

        starts = h_dict["starts"]
        vals = h_dict["vals"]
        feats = h_dict["feats"]
        threshs = h_dict["threshs"]
        lefts = h_dict["lefts"]
        rights = h_dict["rights"]
        is_leaf = h_dict["is_leaf"]
        nc = self.k

        out = np.tile(h_dict["base"], (len(Zt), 1))
        for i in range(len(Zt)):
            x = Zt[i]
            for t_idx in range(len(starts)):
                idx = int(starts[t_idx])
                while not is_leaf[idx]:
                    idx = int(lefts[idx]) if x[feats[idx]] <= threshs[idx] else int(rights[idx])
                out[i, t_idx % nc] += vals[idx]
        out -= out.max(1, keepdims=True)
        e = np.exp(out)
        return e / e.sum(1, keepdims=True)

    def _predict_bin01_view_proba(self, bv, X: np.ndarray) -> np.ndarray:
        m = self.b01_meta
        Xs = ((np.atleast_2d(X).astype(np.float64) - bv["mean"]) / bv["scale"]) * self.group_w
        wh, wg, wc = m["bw"]
        Ah = _l2_normalize((_l2_normalize(Xs[:, m["hog_idx"]]) - bv["ph_mean"]) @ bv["ph_comp_T"]) * wh
        Ag = _l2_normalize((_l2_normalize(Xs[:, m["grid_idx"]]) - bv["pg_mean"]) @ bv["pg_comp_T"]) * wg
        Ac = _l2_normalize(Xs[:, m["comp_idx"]]) * wc
        Xt = _l2_normalize(np.hstack([Ah, Ag, Ac]))
        d2 = (Xt ** 2).sum(1)[:, None] + bv["sv_sq"][None, :] - 2.0 * (Xt @ bv["sv_T"])
        K = np.exp(-bv["gamma"] * np.maximum(d2, 0.0))
        dec = K @ bv["dual"] + bv["intercept"]
        logit = np.clip(dec * bv["cal_coef"] + bv["cal_b"], -50.0, 50.0)
        p1 = 1.0 / (1.0 + np.exp(-logit))
        return np.column_stack([1.0 - p1, p1])

    def _predict_bin01_proba(self, X_or_views, view_idx=None) -> np.ndarray:
        if isinstance(X_or_views, (list, tuple)):
            n = len(np.atleast_2d(X_or_views[0]))
            p_bin = np.zeros((n, 2), dtype=np.float64)
            for bi, bv in enumerate(self.b01_views):
                xv = X_or_views[min(bi, len(X_or_views) - 1)]
                p_bin += self.b01_view_weights[bi] * self._predict_bin01_view_proba(bv, xv)
            return p_bin / p_bin.sum(1, keepdims=True)
        bi = 0 if view_idx is None else min(view_idx, len(self.b01_views) - 1)
        return self._predict_bin01_view_proba(self.b01_views[bi], X_or_views)

    def _apply_bin01_refinement(self, P5: np.ndarray, X_or_views, view_idx=None) -> np.ndarray:
        if not self.has_bin01:
            return P5
        out = P5.copy()
        p_bin = self._predict_bin01_proba(X_or_views, view_idx=view_idx)
        s01 = out[:, 0] + out[:, 1]
        w = self.b01_meta["alpha"] * np.clip((s01 - 0.70) / 0.30, 0.0, 1.0)
        out[:, 0] = (1.0 - w) * out[:, 0] + w * (s01 * p_bin[:, 0])
        out[:, 1] = (1.0 - w) * out[:, 1] + w * (s01 * p_bin[:, 1])
        return out

    def predict_view_proba(self, view_idx: int, X: np.ndarray) -> np.ndarray:
        p_svm = self._predict_svm_view_proba(view_idx, X)
        if view_idx in self.hgb_by_view and self.hgb_blend > 0.0:
            p_hgb = self._predict_hgb_proba(self.hgb_by_view[view_idx], X)
            p_out = (1.0 - self.hgb_blend) * p_svm + self.hgb_blend * p_hgb
        else:
            p_out = p_svm
        if self.has_bin01 and (view_idx == 0 or len(self.b01_views) > 1):
            p_out = self._apply_bin01_refinement(p_out, X, view_idx=view_idx)
        return p_out

    def predict_proba(self, X_per_view) -> np.ndarray:
        if isinstance(X_per_view, (list, tuple)):
            p_svm = np.zeros((len(np.atleast_2d(X_per_view[0])), self.k), dtype=np.float64)
            for i in range(self.n_views):
                p_svm += self.view_weights[i] * self._predict_svm_view_proba(i, X_per_view[i])
            p_svm /= p_svm.sum(1, keepdims=True)
            if self.hgbs and self.hgb_blend > 0.0:
                p_hgb = np.zeros_like(p_svm)
                for j, hd in enumerate(self.hgbs):
                    p_hgb += self.hgb_weights[j] * self._predict_hgb_proba(hd, X_per_view[hd["view_idx"]])
                p_hgb /= p_hgb.sum(1, keepdims=True)
                p_tot = (1.0 - self.hgb_blend) * p_svm + self.hgb_blend * p_hgb
            else:
                p_tot = p_svm
            p_tot = self._apply_bin01_refinement(p_tot, X_per_view)
            return p_tot / p_tot.sum(1, keepdims=True)
        return self.predict_view_proba(0, X_per_view)

    def predict(self, X_per_view) -> np.ndarray:
        return self.classes[np.argmax(self.predict_proba(X_per_view), axis=1)]


def load_bundle(path):
    z = np.load(path, allow_pickle=False)
    if "is_multiview" in z.files:
        return MultiViewBundle(z)
    return Bundle(z)
