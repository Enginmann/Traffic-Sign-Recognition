"""
Build the V10 training feature matrix  ->  features/v10_train.npz

    python -m src.v10.build_dataset            (~1.5 min on 8 cores)

For every real training image (folders 0/ 1/ 2/ 3/ 4/, and any new integer folder):
    1 clean sample  +  K_c degraded twins (augment.random_degrade)
each passed through EXACTLY the same preprocess() + extract() that predict.py uses.

    K_c = TWINS * max(1, round(n_largest / n_c) - 1)       (TWINS = 2, capped at 40)
        -> classes 1-4: K = 2   (every physical sign is seen twice with a defect)
        -> class 0 (Speed 20, 210 images, 7 signs): K = 20  -> 4,410 samples, about twice
           the size of the largest class, so the rare class is seen under many defects.
Total: 6,960 real + 17,700 twins = 24,660 samples.
TWINS = 1 -> 15,810 samples: CV-filtered 90.05 / 05 96.30; TWINS = 2: 90.94 / 96.96.
A fixed seed per image -> the matrix is bit-identical on every run.

Also saved (X_filt, filt_name): every real image once more after ONE deterministic filter of the
TA suite (tools/ta_filter_suite.py, cycling through the 41 core filters). These rows are NEVER
trained on; cross-validation uses them to score each held-out sign "with a defect".
"""
import os
import sys
import glob
import time
import multiprocessing as mp
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from src.v10.preprocess import preprocess          # noqa: E402
from src.v10.features import extract               # noqa: E402
from src.v10.augment import random_degrade, geom_jitter   # noqa: E402
from src.v10.ta_damage import ta_damage            # noqa: E402

SEED = 2026
TWINS = 2
K_CAP = 40


def class_folders(root=ROOT):
    """Every integer-named sub-folder is a class (drop a folder '5/' in -> new class)."""
    return sorted(int(d) for d in os.listdir(root)
                  if d.isdigit() and os.path.isdir(os.path.join(root, d)))


def track_of(path, cls):
    """GTSRB names: <class>_<track>_<frame>.png -> frames of one physical sign share a track."""
    parts = os.path.splitext(os.path.basename(path))[0].split("_")
    return f"{cls}_{parts[1] if len(parts) >= 3 else parts[0]}"


def _work(args):
    path, cls, K, seed, safe_geom, i = args
    cv2.setNumThreads(1)
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    rng = np.random.default_rng(seed)
    out = [extract(preprocess(img))]
    for _ in range(K):
        out.append(extract(preprocess(random_degrade(img, rng, safe_geom=safe_geom))))
    ta_rng = np.random.default_rng(seed + 10 ** 6)  # own stream: the copies above stay identical
    for j in range(K):                             # K more copies with shadow / rain / sun flare
        base = img if j % 2 == 0 else geom_jitter(img, ta_rng)
        out.append(extract(preprocess(ta_damage(base, ta_rng))))
    # evaluation-only copy: one TA-suite filter (own seed, does not touch the twins' random stream).
    # tools/ is a local evaluation folder (not in the submission): without it, training still works
    # and only the "filtered" half of the --cv report is unavailable (it then repeats the clean image).
    try:
        from tools.ta_filter_suite import FILTERS, EXOTIC
    except ImportError:
        return cls, track_of(path, cls), np.stack(out), out[0], "none"
    core = [f for f in FILTERS if f not in EXOTIC and f != "clean"]
    fname = core[i % len(core)]
    filt = extract(preprocess(FILTERS[fname](img, 5000 + i)))
    return cls, track_of(path, cls), np.stack(out), filt, fname


def copies_per_class(counts):
    n_max = max(counts.values())
    return {c: int(min(K_CAP, TWINS * max(1, round(n_max / n) - 1))) for c, n in counts.items()}


def main(out_path=None, workers=None, geom_safe=()):
    out_path = out_path or os.path.join(ROOT, "features", "v10_train.npz")
    files = {c: sorted(glob.glob(os.path.join(ROOT, str(c), "*.png"))) for c in class_folders()}
    K = copies_per_class({c: len(f) for c, f in files.items()})
    tasks, i = [], 0
    for c, fs in files.items():
        print(f"class {c}: {len(fs)} real x (1 + {K[c]} + {K[c]}) = {len(fs) * (1 + 2 * K[c])} samples")
        for f in fs:
            tasks.append((f, c, K[c], SEED + i, c in geom_safe, i)); i += 1
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    t0 = time.time()
    X, y, trk, aug, Xf, fn = [], [], [], [], [], []
    with mp.get_context("spawn").Pool(workers) as pool:
        for n, (c, t, F, filt, fname) in enumerate(pool.imap(_work, tasks, chunksize=8)):
            X.append(F); y += [c] * len(F); trk += [t] * len(F); aug += [0] + [1] * (len(F) - 1)
            Xf.append(filt); fn.append(fname)
            if n % 1000 == 0:
                print(f"  {n}/{len(tasks)} images  {time.time() - t0:.0f}s", flush=True)
    X = np.concatenate(X).astype(np.float32)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(out_path, X=X, y=np.array(y), tracks=np.array(trk), is_aug=np.array(aug),
                        X_filt=np.stack(Xf).astype(np.float32), filt_name=np.array(fn))
    print(f"saved {X.shape} -> {out_path}  ({time.time() - t0:.0f}s)")
    if fn and fn[0] == "none":
        print("note: tools/ta_filter_suite.py not found -> no filtered CV copies "
              "(the model is unaffected; only 'train.py --cv' filtered scores are missing)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--geom-safe", default="", help="classes whose mirror image is another sign")
    a = ap.parse_args()
    main(a.out, a.workers, tuple(int(c) for c in a.geom_safe.split(",") if c.strip()))
