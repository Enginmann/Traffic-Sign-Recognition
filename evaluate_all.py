#!/usr/bin/env python3
"""
Evaluate predictions on all test sets and compute Weighted F1, Macro F1, Accuracy.
Extracts ground-truth class from filenames (e.g. '2020_c2_deep_night.png' -> class 2).
"""
import os, sys, csv, re
import numpy as np

curr_dir = os.path.dirname(os.path.abspath(__file__))
if curr_dir not in sys.path:
    sys.path.insert(0, curr_dir)

from src.v7.eval_harness import full_report, format_report

def extract_gt_class(filename):
    """
    Extract ground-truth class from filename. Handles all naming conventions:
      01: '1000_class0_clean.png'       -> class 0
      02: '2020_c2_deep_night.png'      -> class 2
      03: 'class0_00000_00000_00000.png'-> class 0
      04: 'class0_deg0_00000_...'       -> class 0
      05: 'c0_camera_far_0000.png'      -> class 0
    """
    # Pattern 1: starts with 'class' followed by digit
    m = re.match(r'class(\d+)', filename)
    if m:
        return int(m.group(1))
    # Pattern 2: starts with 'c' followed by digit and underscore (e.g. c0_camera...)
    m = re.match(r'^c(\d+)_', filename)
    if m:
        return int(m.group(1))
    # Pattern 3: '_class' followed by digit (e.g. 1000_class0_clean)
    m = re.search(r'_class(\d+)', filename)
    if m:
        return int(m.group(1))
    # Pattern 4: '_c' followed by digit and underscore (e.g. 2020_c2_deep_night)
    m = re.search(r'_c(\d+)_', filename)
    if m:
        return int(m.group(1))
    return None

def evaluate_csv(csv_path, label):
    if not os.path.exists(csv_path):
        print(f"  [SKIP] {csv_path} not found")
        return None, None

    y_true, y_pred = [], []
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            fname = row['file_name']
            pred = int(row['class'])
            gt = extract_gt_class(fname)
            if gt is not None:
                y_true.append(gt)
                y_pred.append(pred)

    if not y_true:
        print(f"  [SKIP] No ground-truth labels could be extracted from {csv_path}")
        return None, None

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    rep = full_report(y_true, y_pred)

    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"{'='*70}")
    print(format_report(rep))
    return y_true, y_pred

def main():
    test_sets = [
        ("test_data/01_hard_unseen",    "predictions_01.csv", "01: Hard Unseen (36 images)"),
        ("test_data/02_extreme_hard",   "predictions_02.csv", "02: Extreme Hard (50 images)"),
        ("test_data/03_held_out_clean", "predictions_03.csv", "03: Held-Out Clean (1,380 images)"),
        ("test_data/04_held_out_degraded", "predictions_04.csv", "04: Held-Out Degraded (2,880 images)"),
        ("test_data/05_gtsrb_4000_stress", "predictions_05.csv", "05: GTSRB Stress (4,000 images)"),
    ]

    # Generate predictions for each test set
    print("Generating predictions for all test sets...")
    for input_dir, output_csv, label in test_sets:
        if os.path.isdir(input_dir):
            cmd = f'python predict.py --input-dir "{input_dir}" --output-csv "{output_csv}"'
            print(f"  Running: {cmd}")
            os.system(cmd)

    # Evaluate each
    all_true, all_pred = [], []
    for _, output_csv, label in test_sets:
        yt, yp = evaluate_csv(output_csv, label)
        if yt is not None:
            all_true.append(yt)
            all_pred.append(yp)

    # Combined evaluation
    if all_true:
        combined_true = np.concatenate(all_true)
        combined_pred = np.concatenate(all_pred)
        rep = full_report(combined_true, combined_pred)
        print(f"\n{'='*70}")
        print(f"  COMBINED TOTAL ({len(combined_true)} images)")
        print(f"{'='*70}")
        print(format_report(rep))

if __name__ == "__main__":
    main()
