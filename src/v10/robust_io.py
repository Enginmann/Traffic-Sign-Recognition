"""
robust_io.py -- autograder-safe file handling (project brief sections 5.4 - 5.7).

Rules enforced here (each one is a "score of zero" risk in the brief):
  * only files whose name ends with ".png" are processed, everything else is ignored  (5.5)
  * one CSV row for EVERY .png file, even an unreadable one (e.g. macOS '._1234.png')  (5.6/5.7)
  * header exactly "file_name,class", full file name, integer label                    (5.6)
  * never crash: an unreadable image gets the most frequent class                      (5.7)
  * sorted listing + single-threaded OpenCV -> identical CSV on every run              (5.4)
"""
import csv
import os
import cv2
import numpy as np

DEFAULT_CLASS = 1          # Speed 30: the most frequent class (best blind guess)


def list_pngs(input_dir):
    names = [n for n in os.listdir(input_dir)
             if n.endswith(".png") and os.path.isfile(os.path.join(input_dir, n))]
    return sorted(names)


def load_bgr_uint8(path):
    """Return an HxWx3 uint8 BGR image, or None if the file cannot be decoded.
    Handles grayscale, RGBA (composited on neutral grey), 16-bit and palette PNGs."""
    try:
        data = np.fromfile(path, dtype=np.uint8)          # also works with unicode paths
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    except Exception:
        return None
    if img is None or img.size == 0:
        return None
    if img.dtype == np.uint16:
        img = (img / 257.0).round().astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        a = img[..., 3:4].astype(np.float32) / 255.0
        bg = np.full_like(img[..., :3], 128, dtype=np.uint8)
        return (img[..., :3] * a + bg * (1 - a)).astype(np.uint8)
    if img.shape[2] == 2:
        return cv2.cvtColor(img[..., 0], cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(img[..., :3])


def write_csv(path, rows):
    """rows: iterable of (file_name, int_class). Header EXACTLY 'file_name,class'."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file_name", "class"])
        for name, c in rows:
            w.writerow([name, int(c)])


def safe_threads():
    """Call once at the top of predict.py: deterministic, no thread over-subscription."""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    cv2.setNumThreads(1)
