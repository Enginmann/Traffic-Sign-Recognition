#!/usr/bin/env python3
"""
Traffic Sign Recognition - Autograder Prediction Entrypoint (V7 Multi-View Engine)
Complies strictly with Course Project Submission Contract (Section 5)

Command:
    python predict.py --input-dir [path to test images] --output-csv predictions.csv
"""

import os
import sys
import argparse
import re
import numpy as np

curr_dir = os.path.dirname(os.path.abspath(__file__))
if curr_dir not in sys.path:
    sys.path.insert(0, curr_dir)

from src.v7.robust_io import safe_threads, list_pngs, load_bgr_uint8, write_csv
from src.v7.infer import load_model, predict_class, DEFAULT_CLASS
from src.v7.eval_harness import full_report, format_report

safe_threads()

def extract_gt_class(filename):
    """
    Extract ground-truth class from filename if available.
    Supports naming patterns:
      '1000_class0_clean.png'       -> 0
      '2020_c2_deep_night.png'      -> 2
      'class0_00000_00000_00000.png'-> 0
      'class0_deg0_00000_...'       -> 0
      'c0_camera_far_0000.png'      -> 0
    """
    m = re.match(r'class(\d+)', filename, re.IGNORECASE)
    if m:
        return int(m.group(1))
    m = re.match(r'^c(\d+)_', filename, re.IGNORECASE)
    if m:
        return int(m.group(1))
    m = re.search(r'_class(\d+)', filename, re.IGNORECASE)
    if m:
        return int(m.group(1))
    m = re.search(r'_c(\d+)_', filename, re.IGNORECASE)
    if m:
        return int(m.group(1))
    return None

def parse_args():
    parser = argparse.ArgumentParser(description="Classify Traffic Sign Images (V7 Multi-View Pipeline)")
    parser.add_argument("--input-dir", required=True, help="Directory containing test images")
    parser.add_argument("--output-csv", required=True, help="Path to output predictions.csv")
    return parser.parse_args()

def resolve_directory(raw_path):
    """
    Directory resolver complying with Course Task B7:
    The directory-resolver may act ONLY if the given path does not exist.
    """
    if os.path.isdir(raw_path):
        return raw_path

    alt_slash = raw_path.replace("\\", "/")
    if os.path.isdir(alt_slash):
        return alt_slash

    for root_candidate in [os.getcwd(), curr_dir]:
        try:
            for d in os.listdir(root_candidate):
                d_full = os.path.join(root_candidate, d)
                if os.path.isdir(d_full) and raw_path.startswith(d):
                    sub = raw_path[len(d):].lstrip("/\\")
                    cand = os.path.join(d_full, sub)
                    if os.path.isdir(cand):
                        return cand
        except Exception:
            pass

    return None

def main():
    args = parse_args()
    
    input_dir = resolve_directory(args.input_dir)
    if input_dir is None:
        print(f"Error: Input directory does not exist: {args.input_dir}", file=sys.stderr)
        sys.exit(1)
        
    infer_model = load_model()

    # Section 5.5: process ONLY files whose names end in .png; ignore everything else.
    # An empty folder gives a CSV with just the header (never fall back to other types).
    try:
        png_files = list_pngs(input_dir)
    except Exception:
        png_files = sorted(f for f in os.listdir(input_dir)
                           if f.endswith('.png') and os.path.isfile(os.path.join(input_dir, f)))

    results = []
    for fname in png_files:
        img_path = os.path.join(input_dir, fname)
        img = load_bgr_uint8(img_path)
        
        if img is None:
            results.append((fname, DEFAULT_CLASS))
            continue
            
        try:
            pred_class = predict_class(infer_model, img)
            results.append((fname, int(pred_class)))
        except Exception:
            results.append((fname, DEFAULT_CLASS))

    # Section 5.6: Header must strictly be 'file_name,class'
    write_csv(args.output_csv, results)
    print(f"Predictions saved successfully to {args.output_csv} ({len(results)} rows)")

    # Ground-truth evaluation if labels are found in filenames
    y_true, y_pred = [], []
    for fname, pred in results:
        gt = extract_gt_class(fname)
        if gt is not None:
            y_true.append(gt)
            y_pred.append(pred)

    if len(y_true) > 0:
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        rep = full_report(y_true, y_pred)
        print("\n" + "=" * 60)
        print("                 EVALUATION METRICS")
        print("=" * 60)
        print(format_report(rep))
        print("=" * 60)
    else:
        print("(Note: No ground-truth labels found in file names to compute metrics)")

if __name__ == '__main__':
    main()
