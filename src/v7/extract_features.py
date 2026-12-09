import os
import sys
import time
import cv2
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.v7.degradations import (
    random_degrade, geom_jitter, motion_blur, defocus_blur, occlusion, low_res
)
from src.v7.preprocessing_v7 import make_views
from src.v7.features_v7 import extract_features_v7, TOTAL_V7_DIM

CLASS_NAMES = [
    "Class 0: Speed 20",
    "Class 1: Speed 30",
    "Class 2: No Heavy Trucks",
    "Class 3: Priority at Intersection",
    "Class 4: Go Straight"
]


def _extract_3views(img):
    v1, v2, v3 = make_views(img)
    return (
        extract_features_v7(v1),
        extract_features_v7(v2),
        extract_features_v7(v3),
    )


def process_single_image(args):
    cv2.setNumThreads(1)
    path_str, cls_idx, K, seed = args
    img = cv2.imread(path_str)
    if img is None:
        return []

    fname = os.path.basename(path_str)
    parts = fname.split('_')
    track_id = parts[1] if len(parts) >= 2 else "00000"

    rng = np.random.default_rng(seed)
    samples = []

    # 1. Base clean sample (all 3 views)
    f1, f2, f3 = _extract_3views(img)
    samples.append((f1, f2, f3, cls_idx, track_id, 0))

    # 2. For Class 0 (scarce: 210 clean images), add 3 mild clean-jitter copies
    #    for viewpoint/scale stability without diluting clean boundaries
    n_clean_jitter = 3 if cls_idx == 0 else 0
    for _ in range(n_clean_jitter):
        jit = geom_jitter(img, rng, rot=5, scale=0.06, shift=0.04)
        j1, j2, j3 = _extract_3views(jit)
        samples.append((j1, j2, j3, cls_idx, track_id, 1))

    # 3. K degraded copies (all 3 views)
    # For Class 0 (scarce), use stratified defect coverage so lens_blur, motion_blur,
    # ultra_low_res, and occlusion are guaranteed alongside compound degradations.
    for k in range(K):
        if cls_idx == 0 and k in (0, 1):
            deg_raw = geom_jitter(motion_blur(img, rng, float(rng.uniform(0.3, 0.85))), rng)
        elif cls_idx == 0 and k in (2, 3):
            deg_raw = geom_jitter(defocus_blur(img, rng, float(rng.uniform(0.3, 0.85))), rng)
        elif cls_idx == 0 and k in (4, 5):
            deg_raw = geom_jitter(low_res(img, rng, float(rng.uniform(0.5, 0.95))), rng)
        elif cls_idx == 0 and k in (6, 7):
            deg_raw = geom_jitter(occlusion(img, rng, float(rng.uniform(0.20, 0.70))), rng)
        else:
            deg_raw = random_degrade(img, rng, max_ops=3, p_clean=0.08)
            if rng.random() < 0.55:
                target_side = int(rng.integers(14, 64))
                h_r, w_r = deg_raw.shape[:2]
                scale = target_side / max(h_r, w_r)
                deg_raw = cv2.resize(
                    deg_raw,
                    (max(12, int(w_r * scale)), max(12, int(h_r * scale))),
                    interpolation=cv2.INTER_AREA
                )
        d1, d2, d3 = _extract_3views(deg_raw)
        samples.append((d1, d2, d3, cls_idx, track_id, 1))

    return samples


def build_augmented_dataset(output_path=None):
    if output_path is None:
        output_path = PROJECT_ROOT / "features" / "features_v7_aug.npz"

    print("=" * 80, flush=True)
    print("      V7/V8 MULTI-VIEW MULTI-CONDITION DATASET GENERATION & EXTRACTION", flush=True)
    print("=" * 80, flush=True)

    tasks = []
    task_idx = 0
    for cls_idx in range(5):
        cls_dir = PROJECT_ROOT / str(cls_idx)
        files = sorted(cls_dir.glob("*.png"))
        # Class 0 gets 3 mild clean-jitter + K=11 degraded copies; Classes 1-4 get K=3 degraded copies
        K = 11 if cls_idx == 0 else 3
        mult = 1 + (3 if cls_idx == 0 else 0) + K
        print(f"Class {cls_idx} ({CLASS_NAMES[cls_idx]}): {len(files)} base images x {mult} = {len(files) * mult} samples", flush=True)
        for f in files:
            tasks.append((str(f), cls_idx, K, 10000 + task_idx))
            task_idx += 1

    total_expected = sum(1 + (3 if t[1] == 0 else 0) + t[2] for t in tasks)
    print(f"\nTotal tasks: {len(tasks)} raw images -> {total_expected} multi-view samples (3 views each, {TOTAL_V7_DIM} dims/view)", flush=True)
    print("Extracting features across CPU cores...", flush=True)

    t0 = time.time()
    all_v1, all_v2, all_v3 = [], [], []
    all_labels, all_tracks, all_is_aug = [], [], []

    n_workers = min(8, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for batch_res in ex.map(process_single_image, tasks, chunksize=25):
            for f1, f2, f3, lbl, trk, is_aug in batch_res:
                all_v1.append(f1)
                all_v2.append(f2)
                all_v3.append(f3)
                all_labels.append(lbl)
                all_tracks.append(trk)
                all_is_aug.append(is_aug)

    all_v1 = np.array(all_v1, dtype=np.float32)
    all_v2 = np.array(all_v2, dtype=np.float32)
    all_v3 = np.array(all_v3, dtype=np.float32)
    all_labels = np.array(all_labels, dtype=np.int64)
    all_tracks = np.array(all_tracks)
    all_is_aug = np.array(all_is_aug, dtype=np.int32)

    elapsed = time.time() - t0
    print(f"\nExtraction complete in {elapsed:.1f} s ({elapsed / len(all_labels) * 1000:.2f} ms / sample)", flush=True)
    print(f"Feature matrix shape per view: {all_v1.shape}", flush=True)
    for c in range(5):
        print(
            f"  Class {c}: {np.sum(all_labels == c)} samples "
            f"(Clean: {np.sum((all_labels == c) & (all_is_aug == 0))}, "
            f"Degraded: {np.sum((all_labels == c) & (all_is_aug == 1))})",
            flush=True
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(output_path),
        features=all_v1,
        features_v1=all_v1,
        features_v2=all_v2,
        features_v3=all_v3,
        labels=all_labels,
        tracks=all_tracks,
        is_aug=all_is_aug,
    )
    print(f"Saved multi-view feature archive: {output_path}", flush=True)
    return output_path


if __name__ == "__main__":
    build_augmented_dataset()
