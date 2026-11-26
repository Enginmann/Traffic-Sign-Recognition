"""
eval_harness.py -- ONE frozen way to score every V7 change.

Competition metric = WEIGHTED F1 on the hidden set (brief sec. 7), so report it first,
plus macro-F1, per-class P/R/F1, per-condition accuracy, 95% CI and paired significance.

    rep = full_report(y_true, y_pred, groups=track_ids, cond=condition_names)
    print(format_report(rep))
    cmp = compare(y_true, pred_v6, pred_v7, groups, cond)     # paired V6 vs V7
    gate_ok, msgs = regression_gate(cmp, max_drop_pp=1.5)
"""
import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix


def _f1s(y, p):
    return (f1_score(y, p, average="weighted", zero_division=0),
            f1_score(y, p, average="macro", zero_division=0))


def cluster_bootstrap_ci(y, p, groups, n_boot=400, seed=0):
    """Resample whole TRACKS (frames of one track are not independent)."""
    rng = np.random.default_rng(seed)
    g = np.asarray(groups)
    ug = np.unique(g)
    idx_by = {u: np.where(g == u)[0] for u in ug}
    w, m = [], []
    for _ in range(n_boot):
        pick = rng.choice(ug, len(ug), replace=True)
        ii = np.concatenate([idx_by[u] for u in pick])
        a, b = _f1s(y[ii], p[ii]); w.append(a); m.append(b)
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return {"weighted_f1_ci": q(w), "macro_f1_ci": q(m)}


def full_report(y, p, groups=None, cond=None, n_boot=400):
    y, p = np.asarray(y), np.asarray(p)
    wf, mf = _f1s(y, p)
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, zero_division=0)
    rep = {"n": len(y), "acc": float((y == p).mean()), "weighted_f1": wf, "macro_f1": mf,
           "per_class": {int(c): dict(P=float(pr[i]), R=float(rc[i]), F1=float(f1[i]), n=int(sup[i]))
                         for i, c in enumerate(np.unique(np.concatenate([y, p])))
                         if i < len(pr)},
           "confusion": confusion_matrix(y, p).tolist()}
    if groups is not None:
        rep.update(cluster_bootstrap_ci(y, p, groups, n_boot))
    if cond is not None:
        c = np.asarray(cond)
        rep["per_condition"] = {str(k): float((y[c == k] == p[c == k]).mean()) for k in np.unique(c)}
        rep["worst_condition_acc"] = min(rep["per_condition"].values())
    return rep


def mcnemar_exact(y, pa, pb):
    """Paired exact test: is B better than A?  returns (b_only_right, a_only_right, p_two_sided)."""
    from math import comb
    ra, rb = (np.asarray(y) == np.asarray(pa)), (np.asarray(y) == np.asarray(pb))
    n01, n10 = int((~ra & rb).sum()), int((ra & ~rb).sum())     # B fixes / B breaks
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n)
    return n01, n10, p


def compare(y, pa, pb, groups=None, cond=None):
    y, pa, pb = map(np.asarray, (y, pa, pb))
    out = {"A": full_report(y, pa, groups, cond, 200), "B": full_report(y, pb, groups, cond, 200)}
    out["fixed"], out["broken"], out["mcnemar_p"] = mcnemar_exact(y, pa, pb)
    if cond is not None:
        c = np.asarray(cond)
        out["cond_delta_pp"] = {str(k): 100 * float((pb[c == k] == y[c == k]).mean()
                                                   - (pa[c == k] == y[c == k]).mean())
                                for k in np.unique(c)}
    return out


def regression_gate(cmp, max_drop_pp=1.5, protected=("clean", "half_shadow", "diagonal_shadow",
                                                     "solar_glare", "heavy_fog", "deep_night")):
    """V7 is accepted only if weighted-F1 does not fall AND no protected condition drops > max_drop_pp.
       (V6 regressed 6 illumination/noise conditions by 1.2-4.0 pp: never again.)"""
    msgs, ok = [], True
    if cmp["B"]["weighted_f1"] < cmp["A"]["weighted_f1"] - 1e-9:
        ok = False; msgs.append("weighted F1 decreased")
    for k, d in cmp.get("cond_delta_pp", {}).items():
        if k in protected and d < -max_drop_pp:
            ok = False; msgs.append(f"REGRESSION {k}: {d:+.1f} pp")
    return ok, msgs


def format_report(r):
    s = [f"N={r['n']}  acc={100*r['acc']:.2f}  weightedF1={100*r['weighted_f1']:.2f}  macroF1={100*r['macro_f1']:.2f}"]
    if "weighted_f1_ci" in r:
        a, b = r["weighted_f1_ci"]; s.append(f"  weightedF1 95%CI (track-bootstrap): [{100*a:.2f}, {100*b:.2f}]")
    for c, d in r["per_class"].items():
        s.append(f"  class {c}: P={100*d['P']:.1f} R={100*d['R']:.1f} F1={100*d['F1']:.1f} n={d['n']}")
    for k, v in sorted(r.get("per_condition", {}).items(), key=lambda t: t[1]):
        s.append(f"  cond {k:22s} {100*v:5.1f}%")
    return "\n".join(s)


def group_scale(X, slices, weights):
    """Per-feature-group weight applied AFTER StandardScaler so 1,476 HOG dims do not drown
    7 colour dims in the RBF distance.  slices: {name: slice}; weights: {name: w}.
    Default heuristic: w_g = 1/sqrt(dim_g)  (equal total variance per group), then tune."""
    X = X.copy()
    for n, sl in slices.items():
        X[:, sl] *= weights.get(n, 1.0)
    return X


def default_group_weights(slices):
    return {n: 1.0 / np.sqrt(max(sl.stop - sl.start, 1)) for n, sl in slices.items()}


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    n = 600
    y = rng.integers(0, 5, n); g = np.repeat(np.arange(n // 30), 30)
    cond = np.tile(np.array(["clean", "half_shadow", "motion_blur"]), n // 3)
    pa = np.where(rng.random(n) < .85, y, rng.integers(0, 5, n))
    pb = np.where(rng.random(n) < .90, y, rng.integers(0, 5, n))
    r = full_report(y, pb, g, cond); print(format_report(r)[:300])
    c = compare(y, pa, pb, g, cond); print("fixed/broken/p:", c["fixed"], c["broken"], round(c["mcnemar_p"], 4))
    print("gate:", regression_gate(c))
    sl = {"hog": slice(0, 100), "color": slice(100, 107)}
    print({k: round(v, 3) for k, v in default_group_weights(sl).items()})
    print("eval_harness OK")
