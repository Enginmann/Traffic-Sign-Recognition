"""
V10 training -> models/v10/model.joblib (the only model file predict.py needs).

    python -m src.v10.train                         # fit on ALL training images (the submitted model)
    python -m src.v10.train --cv                    # 5-fold sign-grouped cross-validation report
    python -m src.v10.train --cv --repeats 10       # 10 different 5-fold splits (50 runs): mean +- std
    python -m src.v10.train --cv --loto             # leave-one-sign-out: 232 runs, each physical sign
                                                    #   tested against a model of ALL the other signs
    (--jobs N runs N train/test runs in parallel)

Zero leakage in every scheme: the group is the PHYSICAL SIGN (track). All ~30 frames of a sign
AND all of its augmented twins go to the same side (train or test); this is asserted in every
run. Classes are split separately (stratified), so every fold contains every class 0..4.
Held-out images are scored clean and after one TA-suite filter each (X_filt, never trained on).

Model = TwoStageModel(main, specialist, threshold)
  main       : 5-class RBF-SVM on MAIN_GROUPS  (shape + colour + thumbnail + blur-invariant LPQ)
  specialist : Speed 20 vs Speed 30 RBF-SVM on SPEC_GROUPS (signed digit HOG + Haar + DoG HOG)
  threshold  : specialist says "30" when its decision > SPEC_T

Hyper-parameters (all checked with sign-grouped CV; results within +-0.3 pt for C 3..30 and
PCA 100..400, so the simple round values are kept):
  MAIN_PCA = 200, MAIN_C = 10     SPEC_PCA = 150, SPEC_C = 10     gamma = 'scale'
SPEC_T = -0.5: the real test has 12x more Speed-30 than Speed-20 images (60 : 720). Bayes:
with unequal priors the boundary moves toward the rare class, i.e. an unreadable digit is
called "30". Measured for V10 (5 x 80/20 by sign, filtered weighted F1): t 0 / -0.25 / -0.5 /
-0.75 / -1 -> 91.20 / 91.86 / 92.18 / 92.05 / 91.60; -0.5 is also best on 05 and the suite.
"""
import os
import sys
import time
import argparse
import numpy as np
import joblib
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from src.v10.model import Stage, TwoStageModel, MODEL_PATH          # noqa: E402
from src.v10.features import MAIN_GROUPS, SPEC_GROUPS, TRI_GROUPS, GROUP_WEIGHTS  # noqa: E402

MAIN_PCA, MAIN_C = 200, 10.0
SPEC_PCA, SPEC_C = 150, 10.0
SPEC_T = -0.5
SPEED = (0, 1)
TRIANGLES = (3, 6)          # Priority vs Uneven Road: same outline and colours, other symbol
DATA = os.path.join(ROOT, "features", "v10_train.npz")


def load_data(path=DATA):
    d = np.load(path)
    Xf = d["X_filt"] if "X_filt" in d.files else None
    return d["X"], d["y"], d["tracks"], d["is_aug"], Xf


def fit_model(X, y, speed=SPEED, t=SPEC_T):
    main = Stage(MAIN_GROUPS, GROUP_WEIGHTS, MAIN_PCA, MAIN_C).fit(X, y)
    speed = tuple(c for c in speed if c in set(y.tolist()))
    spec = None
    if len(speed) >= 2:
        s = np.isin(y, speed)
        spec = Stage(SPEC_GROUPS, GROUP_WEIGHTS, SPEC_PCA, SPEC_C).fit(X[s], y[s])
    tri = None
    if set(TRIANGLES) <= set(y.tolist()):          # same features as 20 vs 30, on the triangle crop
        s = np.isin(y, TRIANGLES)
        tri = Stage(TRI_GROUPS, GROUP_WEIGHTS, SPEC_PCA, SPEC_C).fit(X[s], y[s])
    return TwoStageModel(main, spec, t, speed, tri)


def cv_splits(y_real, tr_real, folds=5, repeats=1, loto=False):
    """Yield (repeat, train_idx, test_idx) over the REAL images, grouped by physical sign.
    repeats: different random 5-fold partitions (repeat 0 = the original single 5-fold).
    loto   : leave-one-sign-out, every sign is the test set once (all others train)."""
    if loto:
        for t in np.unique(tr_real):
            yield 0, np.where(tr_real != t)[0], np.where(tr_real == t)[0]
        return
    for r in range(repeats):
        sgkf = StratifiedGroupKFold(folds, shuffle=True, random_state=r)
        for a, b in sgkf.split(np.zeros(len(y_real)), y_real, tr_real):
            yield r, a, b


def _cv_run(X, y, tr, real_idx, b, speed, Xf):
    """One train/test run. b indexes the held-out REAL images; every row (real or twin) of a
    held-out sign is excluded from training."""
    test_signs = np.unique(tr[real_idx[b]])
    use = ~np.isin(tr, test_signs)
    leak = np.intersect1d(np.unique(tr[use]), test_signs)
    assert leak.size == 0, f"leakage: signs {leak} on both sides"
    m = fit_model(X[use], y[use], speed)
    return m.predict(X[real_idx[b]]), (m.predict(Xf[b]) if Xf is not None else None), int(use.sum())


def _summary(name, yr, P):
    """P: one row of predictions per repeat (every real image predicted once per repeat)."""
    s = np.array([[accuracy_score(yr, p), f1_score(yr, p, average="weighted"),
                   f1_score(yr, p, average="macro")] for p in P]) * 100
    pm = lambda j: f"{s[:, j].mean():6.2f}" + (f" +- {s[:, j].std():4.2f} (min {s[:, j].min():.2f})" if len(P) > 1 else "")
    print(f"{name:26s} acc {pm(0)}  weighted F1 {pm(1)}  macro F1 {pm(2)}")
    rec = [np.mean(np.concatenate([p[yr == c] for p in P]) == c) * 100 for c in np.unique(yr)]
    print(f"{'':26s} recall per class: " + "  ".join(f"{c}: {r:.1f}" for c, r in zip(np.unique(yr), rec)))
    return np.concatenate([confusion_matrix(yr, p, labels=np.unique(yr))[None] for p in P]).sum(0)


def cross_validate(X, y, tr, aug, speed=SPEED, folds=5, repeats=1, loto=False, Xf=None, jobs=1):
    """Sign-grouped CV (see module docstring); scores held-out CLEAN images and, if X_filt is
    available, the same held-out images after one TA-suite filter."""
    from joblib import Parallel, delayed
    real_idx = np.where(aug == 0)[0]
    yr, trr = y[real_idx], tr[real_idx]
    splits = list(cv_splits(yr, trr, folds, repeats, loto))
    mode = "leave-one-sign-out" if loto else f"{repeats} x {folds}-fold"
    print(f"CV {mode}: {len(splits)} train/test runs over {len(np.unique(trr))} physical signs "
          f"(frames + twins of a sign always on one side, checked in every run)", flush=True)
    t0 = time.time()
    out = Parallel(n_jobs=jobs)(delayed(_cv_run)(X, y, tr, real_idx, b, speed, Xf) for _, _, b in splits)
    n_rep = 1 if loto else repeats
    PC, PF = np.full((n_rep, len(yr)), -1), np.full((n_rep, len(yr)), -1)
    for (r, _, b), (pc, pf, n_train) in zip(splits, out):
        PC[r, b] = pc
        if pf is not None:
            PF[r, b] = pf
        if not loto and repeats == 1:
            print(f"  run: train {n_train} samples, held-out {len(b)} real images "
                  f"({len(np.unique(trr[b]))} signs), acc {accuracy_score(yr[b], pc):.4f}")
    print(f"done: {len(splits)} runs, 0 signs shared between train and test, {time.time() - t0:.0f}s")
    cm = _summary("held-out clean images", yr, PC)
    if Xf is not None:
        _summary("held-out filtered images", yr, PF)
    print("confusion matrix, clean (rows = true class, summed over repeats):")
    print(cm)
    if loto:                                  # the hardest physical signs
        acc = {t: (np.mean(PC[0, trr == t] == yr[trr == t]),
                   np.mean(PF[0, trr == t] == yr[trr == t]) if Xf is not None else np.nan)
               for t in np.unique(trr)}
        worst = sorted(acc, key=lambda t: acc[t][0] + (acc[t][1] if Xf is not None else 0))[:8]
        print("hardest signs (clean acc / filtered acc): " +
              ", ".join(f"{t} {100*acc[t][0]:.0f}/{100*acc[t][1]:.0f}" for t in worst))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default=MODEL_PATH)
    ap.add_argument("--cv", action="store_true", help="sign-grouped CV report instead of fitting")
    ap.add_argument("--repeats", type=int, default=1, help="with --cv: number of different 5-fold splits")
    ap.add_argument("--loto", action="store_true", help="with --cv: leave-one-sign-out (232 runs)")
    ap.add_argument("--jobs", type=int, default=1, help="with --cv: parallel train/test runs")
    ap.add_argument("--speed", default=",".join(map(str, SPEED)),
                    help="speed-limit classes for the digit specialist, e.g. 0,1,5")
    a = ap.parse_args()
    speed = tuple(int(c) for c in a.speed.split(",") if c.strip())
    X, y, tr, aug, Xf = load_data(a.data)
    print(f"data {X.shape}  physical signs {len(set(tr))}  samples per class {np.bincount(y).tolist()}")
    if a.cv:
        cross_validate(X, y, tr, aug, speed, repeats=a.repeats, loto=a.loto, Xf=Xf, jobs=a.jobs)
        return
    t0 = time.time()
    m = fit_model(X, y, speed)
    print(f"fit {time.time() - t0:.0f}s  classes {list(m.classes_)}  specialist {m.speed}  "
          f"support vectors main {m.main.svm.n_support_.sum()}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    joblib.dump(m, a.out, compress=3)
    print("saved", a.out, f"{os.path.getsize(a.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
