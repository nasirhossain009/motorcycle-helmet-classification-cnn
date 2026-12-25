"""
Leakage check: are validation or test images near-copies of training images?

Stage 1 (fast): compare 32x32 grayscale thumbnails and keep the 10 most
similar training images for each query image.
Stage 2 (accurate): verify each candidate with ORB keypoints and a robust
affine fit. Copies that are cropped, rescaled, brightened or converted to
grayscale still match, which the perceptual hash in find_breaks.py misses.

    python src/leakage_check.py
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from dataset import build_index, split_index

DEFAULT_DATA_ROOT = Path("data/raw/Helmet Wearing Image Dataset/Correct way/Correct way")

THUMB = 32
TOP_K = 10
MIN_INLIERS = 12


def load_gray(path: Path, max_side: int = 256) -> np.ndarray:
    img = Image.open(path).convert("L")
    scale = max_side / max(img.size)
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def thumbnail_vectors(gray_list) -> np.ndarray:
    """Zero-mean, unit-norm thumbnails, so a dot product is the correlation."""
    vecs = np.stack([cv2.resize(g, (THUMB, THUMB), interpolation=cv2.INTER_AREA).ravel()
                     for g in gray_list]).astype(np.float32)
    vecs -= vecs.mean(axis=1, keepdims=True)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
    return vecs


class OrbCache:
    """Computes ORB descriptors once per image and reuses them."""

    def __init__(self):
        self.orb = cv2.ORB_create(nfeatures=500)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.cache = {}

    def get(self, path: Path):
        if path not in self.cache:
            kp, desc = self.orb.detectAndCompute(load_gray(path), None)
            self.cache[path] = (kp, desc)
        return self.cache[path]

    def inliers(self, a: Path, b: Path) -> int:
        kp_a, des_a = self.get(a)
        kp_b, des_b = self.get(b)
        if des_a is None or des_b is None or len(des_a) < 2 or len(des_b) < 2:
            return 0
        matches = self.matcher.knnMatch(des_a, des_b, k=2)
        good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n.distance]
        if len(good) < 4:
            return 0
        src = np.float32([kp_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        _, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=5.0)
        return 0 if mask is None else int(mask.sum())


def check(query_items, train_items, orb: OrbCache, name: str):
    print(f"\nChecking {name}: {len(query_items)} images against {len(train_items)} training images")
    train_paths = [p for p, _ in train_items]
    train_vecs = thumbnail_vectors([load_gray(p, max_side=THUMB * 4) for p in train_paths])
    query_paths = [p for p, _ in query_items]
    query_vecs = thumbnail_vectors([load_gray(p, max_side=THUMB * 4) for p in query_paths])

    sims = query_vecs @ train_vecs.T
    top = np.argsort(-sims, axis=1)[:, :TOP_K]

    flagged = []
    for qi, q in enumerate(query_paths):
        best_inliers, best_train = 0, None
        for ti in top[qi]:
            n = orb.inliers(q, train_paths[ti])
            if n > best_inliers:
                best_inliers, best_train = n, train_paths[ti]
        if best_inliers >= MIN_INLIERS:
            flagged.append({"query": str(q), "train_match": str(best_train), "inliers": best_inliers})

    pct = 100 * len(flagged) / len(query_paths)
    print(f"{name}: {len(flagged)} of {len(query_paths)} images ({pct:.1f}%) have a near-copy in training")
    for item in sorted(flagged, key=lambda d: -d["inliers"])[:5]:
        print(f"  {item['inliers']:3d} inliers: {Path(item['query']).name} <-> {Path(item['train_match']).name}")
    return {"split": name, "n_query": len(query_paths), "n_flagged": len(flagged),
            "percent_flagged": pct, "matches": flagged}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    splits = split_index(build_index(args.data_root), seed=args.seed)
    orb = OrbCache()
    report = {
        "validation_vs_train": check(splits["val"], splits["train"], orb, "validation"),
        "test_vs_train": check(splits["test"], splits["train"], orb, "test"),
    }

    Path("results").mkdir(exist_ok=True)
    with open("results/leakage_check.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nSaved results/leakage_check.json")


if __name__ == "__main__":
    main()