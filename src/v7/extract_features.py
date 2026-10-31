import os
import sys
import glob
import time
import cv2
import json
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

PROJECT_ROOT = Path(r"d:\CMPG3\1st Term\4- Image\image project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.v7.degradations import random_degrade
from src.v7.preprocessing_v7 import preprocess_image_v7
from src.v7.features_v7 import extract_features_v7, GROUP_SLICES, TOTAL_V7_DIM

CLASS_NAMES = [
    "Class 0: Speed 20",
    "Class 1: Speed 30",
    "Class 2: No Heavy Trucks",
    "Class 3: Priority at Intersection",
    "Class 4: Go Straight"
]

def process_single_image(args):
    path_str, cls_idx, K, seed = args
    img = cv2.imread(path_str)
    if img is None:
        return []
        
    fname = os.path.basename(path_str)
    parts = fname.split('_')
    track_id = parts[1] if len(parts) >= 2 else "00000"
    
    rng = np.random.default_rng(seed)
    samples = []
    
    # 1. Base clean sample
    prep_clean = preprocess_image_v7(img)
    feat_clean = extract_features_v7(prep_clean)
    samples.append((feat_clean, cls_idx, track_id, 0))
    
    # 2. K degraded copies
    for k in range(K):
        deg_raw = random_degrade(img, rng, max_ops=3)
        # Random resolution simulation (p=0.5): downscale to native resolution in [20, 64]
        if rng.random() < 0.5:
            target_side = int(rng.integers(20, 64))
            h_r, w_r = deg_raw.shape[:2]
            scale = target_side / max(h_r, w_r)
            deg_raw = cv2.resize(deg_raw, (max(16, int(w_r * scale)), max(16, int(h_r * scale))), interpolation=cv2.INTER_AREA)
            
        prep_deg = preprocess_image_v7(deg_raw)
        feat_deg = extract_features_v7(prep_deg)
        samples.append((feat_deg, cls_idx, track_id, 1))
        
    return samples


def build_augmented_dataset(output_path=None):
    if output_path is None:
        output_path = PROJECT_ROOT / "features" / "features_v7_aug.npz"
        
    print("=" * 80)
    print("      V7 MULTI-CONDITION TRAINING DATASET GENERATION & EXTRACTION")
    print("=" * 80)
    
    tasks = []
    task_idx = 0
    for cls_idx in range(5):
        cls_dir = PROJECT_ROOT / str(cls_idx)
        files = sorted(cls_dir.glob("*.png"))
        # Class 0 gets K=6 degraded copies; Classes 1-4 get K=2 degraded copies
        K = 6 if cls_idx == 0 else 2
        print(f"Class {cls_idx} ({CLASS_NAMES[cls_idx]}): {len(files)} base images x (1 + {K}) = {len(files) * (1 + K)} samples")
        for f in files:
            tasks.append((str(f), cls_idx, K, 10000 + task_idx))
            task_idx += 1
            
    total_expected = sum(1 + (6 if t[1] == 0 else 2) for t in tasks)
    print(f"\nTotal tasks: {len(tasks)} raw images -> {total_expected} total augmented samples")
    print("Extracting features with ThreadPoolExecutor...")
    
    t0 = time.time()
    all_feats = []
    all_labels = []
    all_tracks = []
    all_is_aug = []
    
    with ThreadPoolExecutor(max_workers=4) as ex:
        for batch_res in ex.map(process_single_image, tasks):
            for feat, lbl, trk, is_aug in batch_res:
                all_feats.append(feat)
                all_labels.append(lbl)
                all_tracks.append(trk)
                all_is_aug.append(is_aug)
                
    all_feats = np.array(all_feats, dtype=np.float32)
    all_labels = np.array(all_labels, dtype=np.int64)
    all_tracks = np.array(all_tracks)
    all_is_aug = np.array(all_is_aug, dtype=np.int32)
    
    elapsed = time.time() - t0
    print(f"\nExtraction complete in {elapsed:.1f} s ({elapsed / len(all_feats) * 1000:.2f} ms / sample)")
    print(f"Feature matrix shape: {all_feats.shape}")
    for c in range(5):
        print(f"  Class {c}: {np.sum(all_labels == c)} samples (Clean: {np.sum((all_labels == c) & (all_is_aug == 0))}, Degraded: {np.sum((all_labels == c) & (all_is_aug == 1))})")
        
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(output_path),
        features=all_feats,
        labels=all_labels,
        tracks=all_tracks,
        is_aug=all_is_aug
    )
    print(f"Saved feature archive: {output_path}")
    return output_path

if __name__ == "__main__":
    build_augmented_dataset()
