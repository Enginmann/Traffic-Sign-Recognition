#!/usr/bin/env python3
"""
Re-train the model that predict.py loads (models/v10/model.joblib, V10 two-stage SVM with the
signed-HOG + Haar + DoG digit specialist) from the class folders
0/ 1/ 2/ 3/ 4/ (and any new integer-named folder, e.g. 5/). The autograder never trains.

    python train.py                  # build features (~1 min) + fit both SVMs (~1 min)
    python train.py --cv             # sign-grouped 5-fold cross-validation report instead
    python train.py --cv --repeats 10 --jobs 4   # 10 different 5-fold splits: mean +- std
    python train.py --cv --loto --jobs 4         # leave-one-sign-out (232 runs, ~1 h)
  (zero leakage: all frames + augmented twins of a physical sign stay on one side)

  2-hour-task switches:
    --speed 0,1,5      speed-limit classes handled by the digit specialist (default 0,1)
    --geom-safe 5,6    classes whose MIRROR image is a different sign (turn left / right):
                       their training twins are never mirrored

Steps: 1) src.v10.build_dataset -> features/v10_train.npz   (1 clean + realistic twins per image)
       2) src.v10.train         -> models/v10/model.joblib
"""
import os
import sys
import argparse
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--cv", action="store_true")
ap.add_argument("--repeats", default="1", help="with --cv: number of different 5-fold splits")
ap.add_argument("--loto", action="store_true", help="with --cv: leave-one-sign-out")
ap.add_argument("--jobs", default="1", help="with --cv: parallel train/test runs")
ap.add_argument("--speed", default="0,1")
ap.add_argument("--geom-safe", default="")
ap.add_argument("--skip-features", action="store_true", help="reuse features/v10_train.npz")
ap.add_argument("--out", default=os.path.join(HERE, "models", "v10", "model.joblib"))
a = ap.parse_args()
feat = os.path.join(HERE, "features", "v10_train.npz")
py = sys.executable
if not a.skip_features:
    subprocess.check_call([py, "-m", "src.v10.build_dataset", "--out", feat, "--geom-safe", a.geom_safe], cwd=HERE)
cmd = [py, "-m", "src.v10.train", "--data", feat, "--speed", a.speed, "--out", a.out]
if a.cv:
    cmd += ["--cv", "--repeats", a.repeats, "--jobs", a.jobs] + (["--loto"] if a.loto else [])
subprocess.check_call(cmd, cwd=HERE)
