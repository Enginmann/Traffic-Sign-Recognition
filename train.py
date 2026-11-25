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
    # either the training set or the test set, never both. Splitting single frames
    # would put near-identical images on both sides and inflate the test score.
    #
    # A fixed seed is still a random split: seed 42 draws the test tracks at random,
    # it just draws the same ones every run. What matters is that the seed is chosen
    # once, before looking at any results, and is never changed because of them.
    # A constant seed also makes training reproducible: same seed -> same split,
    # same model, same reported score.
    #
    # The logically correct order:
    #   1. Choose the seed once and never change it because of results.
    #   2. Compare ideas (a new feature, preprocessing step or parameter) with
    #      grouped cross-validation on the TRAINING tracks only, not on the test set.
    #      Picking whatever scores best on the test tracks would tune on the test set
    #      and make its score optimistic.
    #   3. Report the held-out test score once, at the end.
    #   4. Optionally retrain the final model on all tracks (train + test), since
    #      more data gives a better model; the score from step 3 stays the estimate.
    #
    # Note: class 0 has only 7 physical signs, so the test set holds just 1 of them.
    # A single split says little about class 0; averaging over folds or several
    # seeds is more reliable than any one split.
    parser.add_argument("--seed", type=int, default=42, help="Random seed for the track split (default: 42)")
    args = parser.parse_args()

    train_v7_pipeline(features_path=args.features, test_ratio=args.test_ratio, seed=args.seed)

if __name__ == "__main__":
    main()
