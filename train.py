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
    # NOTE ON THE SEED (train/test split of tracks)
    # ---------------------------------------------
    # The split is always by whole track: all 30 frames of one physical sign go to
    # either the training set or the test set, never both.
    #
    # The FIRST time the model is trained, the held-out test tracks should be chosen
    # at random. Pass any new seed (e.g. --seed 7) to draw a different random set.
    #
    # After that, we keep the seed CONSTANT (default 42) on purpose. It is only used
    # to check whether a change (a new feature, preprocessing step or parameter)
    # really improves the model. With the same test tracks every run, a change in the
    # score comes from our change, not from a luckier or harder random split.
    # It also makes training reproducible: the same seed gives the same split, the
    # same model and the same reported score.
    parser.add_argument("--seed", type=int, default=42, help="Random seed for the track split (default: 42)")
    args = parser.parse_args()

    train_v7_pipeline(features_path=args.features, test_ratio=args.test_ratio, seed=args.seed)

if __name__ == "__main__":
    main()
