import os
import glob
import cv2
import numpy as np

def parse_track_id(filename, class_id=None):
    """
    Extracts the physical track sequence ID from a GTSRB-style image filename.
    Format: '00000_00014.ppm' -> track '00000'.
    Prefixes with class_id if provided to ensure global uniqueness: '0_00000'.
    """
    base = os.path.basename(filename)
    name_no_ext = os.path.splitext(base)[0]
    parts = name_no_ext.split('_')
    track = parts[0] if len(parts) >= 1 else name_no_ext
    if class_id is not None:
        return f"{class_id}_{track}"
    return track

def track_aware_train_test_split(X, y, tracks, test_ratio=0.20, seed=42):
    """
    Enforces Zero-Leakage Track-Aware Partitioning.
    All consecutive video frames belonging to a physical track are placed
    exclusively in the Training set OR exclusively in the Test set.
    """
    np.random.seed(seed)
    train_indices = []
    test_indices = []
    
    classes = np.unique(y)
    for c in classes:
        c_mask = (y == c)
        c_tracks = np.unique(tracks[c_mask])
        n_tracks = len(c_tracks)
        n_test = max(1, int(round(n_tracks * test_ratio)))
        
        perm = np.random.permutation(c_tracks)
        test_track_set = set(perm[:n_test])
        
        for idx in np.where(c_mask)[0]:
            if tracks[idx] in test_track_set:
                test_indices.append(idx)
            else:
                train_indices.append(idx)
                
    train_idx = np.array(train_indices)
    test_idx = np.array(test_indices)
    
    # Verification
    tr_tr = set(tracks[train_idx])
    te_tr = set(tracks[test_idx])
    assert len(tr_tr.intersection(te_tr)) == 0, "Critical Error: Track leakage detected between train and test sets!"
    
    return train_idx, test_idx
