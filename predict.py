#!/usr/bin/env python3
"""
Traffic Sign Recognition -- autograder entry point (V10 two-stage SVM pipeline; loads
models/v10/model.joblib).

    python predict.py --input-dir <folder with .png images> --output-csv predictions.csv

Pipeline per image (all classical, CPU only, deterministic) -- see docs/V10_DESIGN.md:
    load -> preprocess (median if salt&pepper, crop 8 % border, resize 48x48, LAB stretch + CLAHE)
         -> features  (HOG 6-px cells, colour rings, 12x12 template, LPQ)
         -> stage 1: 5-class RBF-SVM
         -> stage 2: if Speed 20/30 -> 20-vs-30 specialist SVM (digit shape only:
                     V10 signed HOG + Haar-like + DoG HOG of the digit area)
Contract (brief section 5): only *.png files, header "file_name,class", one row per .png,
never crash (unreadable file -> most frequent class 1).
"""
import os
import sys
import argparse
import re

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from src.v10.robust_io import safe_threads, list_pngs, load_bgr_uint8, write_csv  # noqa: E402

safe_threads()

import numpy as np  # noqa: E402
from src.v10.model import load_model, DEFAULT_CLASS  # noqa: E402


def label_from_name(name):
    """Optional: ground truth from names like C0_xxx.png / class0_xxx.png (local testing)."""
    m = re.match(r"^(?:[cC]|class)(\d)_", name)
    return int(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser(description="Classify traffic sign images (V10)")
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-csv", required=True)
    a = ap.parse_args()

    if not os.path.isdir(a.input_dir):
        print(f"Error: input directory does not exist: {a.input_dir}", file=sys.stderr)
        write_csv(a.output_csv, [])
        sys.exit(1)

    names = list_pngs(a.input_dir)
    predictor = load_model()
    rows = []
    for n in names:
        img = load_bgr_uint8(os.path.join(a.input_dir, n))
        c = DEFAULT_CLASS if img is None else predictor.predict(img)
        rows.append((n, int(c)))
    write_csv(a.output_csv, rows)
    print(f"Predictions saved to {a.output_csv} ({len(rows)} rows)", flush=True)

    # local convenience: metrics if the file names carry labels (never allowed to fail the run)
    try:
        print_metrics(rows)
    except Exception:
        pass


def print_metrics(rows):
    pairs = [(label_from_name(n), c) for n, c in rows if label_from_name(n) is not None]
    if pairs:
        from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
        y, p = np.array(pairs).T
        print(f"accuracy {100 * accuracy_score(y, p):.2f}%   weighted F1 "
              f"{100 * f1_score(y, p, average='weighted'):.2f}%")
        labels = sorted(int(v) for v in set(y) | set(p))
        print("labels", labels)
        print(confusion_matrix(y, p, labels=labels))


if __name__ == "__main__":
    main()
