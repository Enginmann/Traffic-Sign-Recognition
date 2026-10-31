#!/usr/bin/env python3
"""
Traffic Sign Recognition - Model Training Entrypoint (Pipeline Version 7)
Enforces Zero-Leakage Track-Aware Partitioning and Group-Scaled RBF-SVM Training.

Produces:
    models/v7/model.npz (Pickle-free pure NumPy inference bundle)
"""

import os
import sys
from pathlib import Path

curr_dir = Path(__file__).resolve().parent
if str(curr_dir) not in sys.path:
    sys.path.insert(0, str(curr_dir))

from src.v7.train_v7 import train_v7_pipeline

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Train Traffic Sign Recognition Pipeline (V7)")
    parser.add_argument("--features", default=None, help="Path to precomputed features .npz (defaults to features/features_v7_aug.npz)")
    parser.add_argument("--test-ratio", type=float, default=0.20, help="Held-out track test ratio (default: 0.20)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()

    train_v7_pipeline(features_path=args.features, test_ratio=args.test_ratio, seed=args.seed)

if __name__ == "__main__":
    main()
