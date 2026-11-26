"""
robust_io.py -- autograder-safe image loading + CSV writing (brief sections 5.5 / 5.6 / 5.7).

Rules enforced:
  * a row is written for EVERY file whose name ends with ".png"  (even unreadable ones,
    e.g. macOS '._1234.png' resource forks) -> a missing row counts as wrong anyway
  * NO fallback to .jpg/.bmp (brief: "ignore everything else")
  * never crashes: unreadable image -> default class
  * sorted, deterministic output
"""
import csv
import os
import cv2
import numpy as np

DEFAULT_CLASS = 1          # most frequent class (prior fallback)


def list_pngs(input_dir):
    names = [n for n in os.listdir(input_dir)
             if n.endswith(".png") and os.path.isfile(os.path.join(input_dir, n))]
    return sorted(names)


def load_bgr_uint8(path):
    """Return HxWx3 uint8 BGR or None.  Handles gray, RGBA, 16-bit, palette PNGs."""
    try:
        data = np.fromfile(path, dtype=np.uint8)          # works with unicode paths too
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
    if img.shape[2] == 4:                                  # composite on neutral grey, not black
        a = img[..., 3:4].astype(np.float32) / 255.0
        bg = np.full_like(img[..., :3], 128, dtype=np.uint8)
        return (img[..., :3] * a + bg * (1 - a)).astype(np.uint8)
    if img.shape[2] == 2:
        return cv2.cvtColor(img[..., 0], cv2.COLOR_GRAY2BGR)
    return img[..., :3]


def square_pad_or_stretch(img, lo=0.8, hi=1.25):
    """Near-square -> plain resize later; strongly non-square -> pad (don't distort)."""
    h, w = img.shape[:2]
    ar = w / max(h, 1)
    if lo <= ar <= hi:
        return img
    s = max(h, w)
    top = (s - h) // 2; left = (s - w) // 2
    return cv2.copyMakeBorder(img, top, s - h - top, left, s - w - left,
                              cv2.BORDER_REPLICATE)


def write_csv(path, rows):
    """rows: iterable of (file_name, int_class). Header EXACTLY 'file_name,class'."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file_name", "class"])
        for name, c in rows:
            w.writerow([name, int(c)])


def safe_threads():
    """Call once at top of predict.py -> deterministic + no thread oversubscription."""
    cv2.setNumThreads(1)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")


if __name__ == "__main__":
    import tempfile
    d = tempfile.mkdtemp()
    cv2.imwrite(os.path.join(d, "a.png"), np.zeros((30, 40, 3), np.uint8))
    cv2.imwrite(os.path.join(d, "g.png"), np.zeros((30, 30), np.uint8))
    cv2.imwrite(os.path.join(d, "b16.png"), np.zeros((30, 30, 3), np.uint16))
    cv2.imwrite(os.path.join(d, "rgba.png"), np.zeros((30, 30, 4), np.uint8))
    open(os.path.join(d, "._bad.png"), "wb").write(b"junk")
    open(os.path.join(d, "notes.txt"), "w").write("x")
    open(os.path.join(d, "x.jpg"), "wb").write(b"x")
    names = list_pngs(d)
    assert names == ["._bad.png", "a.png", "b16.png", "g.png", "rgba.png"], names
    for n in names:
        im = load_bgr_uint8(os.path.join(d, n))
        assert (im is None) == (n == "._bad.png"), n
        if im is not None:
            assert im.ndim == 3 and im.shape[2] == 3 and im.dtype == np.uint8
    write_csv(os.path.join(d, "o.csv"), [(n, 1) for n in names])
    assert open(os.path.join(d, "o.csv")).readline().strip() == "file_name,class"
    print("robust_io OK")
