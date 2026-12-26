"""
Near-copy grouping for leakage-free splits.

Finds images that are copies or near-copies of each other (crops, rescaling,
brightness changes, grayscale, consecutive frames) and merges them into groups.
Each group is kept in a single split, so the model never sees a copy of a
test image during training.

Stage 1: 32x32 grayscale thumbnails give each image its TOP_K most similar others.
Stage 2: ORB keypoints plus a robust affine fit score each candidate pair by
         its number of inliers. Pair scores are cached once, so the threshold
         can be changed without repeating the slow step.
Grouping: pairs at or above MIN_INLIERS are joined with union-find.

Choose MIN_INLIERS by running this file directly and reading the table:
    python src/near_copy.py
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

THUMB = 32
TOP_K = 50
MIN_INLIERS = 100         # threshold used for grouping (chosen from the table: natural gap above 60)
STORE_MIN = 5             # keep scores at or above this so thresholds can be tuned later
SCORE_CACHE = Path("data/pair_scores.json")
LINK_CACHE = Path("data/extra_links.json")  # copy pairs found by leakage_check.py


def load_gray(path: Path, max_side: int = 256) -> np.ndarray:
    img = Image.open(path).convert("L")
    scale = max_side / max(img.size)
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def thumbnail_vectors(paths) -> np.ndarray:
    """Zero-mean, unit-norm thumbnails, so a dot product is the correlation."""
    vecs = np.stack([
        cv2.resize(load_gray(p, max_side=THUMB * 4), (THUMB, THUMB), interpolation=cv2.INTER_AREA).ravel()
        for p in paths
    ]).astype(np.float32)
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


def candidate_pairs(paths, top_k: int = TOP_K):
    """Pairs (i, j) with i < j where one is among the top-k most similar thumbnails of the other."""
    vecs = thumbnail_vectors(paths)
    top_k = min(top_k, len(paths) - 1)
    pairs = set()
    chunk = 1000
    for start in range(0, len(paths), chunk):
        sims = vecs[start:start + chunk] @ vecs.T
        for r in range(sims.shape[0]):
            i = start + r
            sims[r, i] = -np.inf  # exclude self
            for j in np.argpartition(-sims[r], top_k)[:top_k]:
                pairs.add((min(i, int(j)), max(i, int(j))))
    return sorted(pairs)


def build_pair_scores(paths) -> dict:
    """Score every candidate pair once and cache the results."""
    paths = [Path(p) for p in paths]
    pairs = candidate_pairs(paths)
    print(f"Scoring {len(pairs)} candidate pairs (this takes a while)...")
    orb = OrbCache()
    scores = []
    for n, (i, j) in enumerate(pairs, 1):
        s = orb.inliers(paths[i], paths[j])
        if s >= STORE_MIN:
            scores.append([i, j, s])
        if n % 10000 == 0:
            print(f"  {n}/{len(pairs)} pairs scored")
    data = {"paths": [str(p) for p in paths], "scores": scores}
    SCORE_CACHE.parent.mkdir(exist_ok=True)
    SCORE_CACHE.write_text(json.dumps(data))
    return data


def load_or_build_scores(paths) -> dict:
    """Use the cached scores if they cover exactly these images in this order."""
    keys = [str(Path(p)) for p in paths]
    if SCORE_CACHE.exists():
        data = json.loads(SCORE_CACHE.read_text())
        if data["paths"] == keys:
            return data
    return build_pair_scores(paths)


def groups_from_scores(n: int, scores, min_inliers: int, extra_pairs=()) -> np.ndarray:
    """Union-find over pairs whose score is at least min_inliers, plus any extra verified pairs."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, s in scores:
        if s >= min_inliers:
            parent[find(i)] = find(j)
    for i, j in extra_pairs:
        parent[find(i)] = find(j)
    roots = [find(i) for i in range(n)]
    ids = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return np.array([ids[r] for r in roots], dtype=int)


def load_extra_links(paths) -> list:
    """Index pairs for the saved extra links whose images are both in this dataset."""
    if not LINK_CACHE.exists():
        return []
    index = {str(Path(p)): i for i, p in enumerate(paths)}
    links = json.loads(LINK_CACHE.read_text())
    return [(index[a], index[b]) for a, b, _ in links if a in index and b in index]


def load_or_build_groups(paths, min_inliers: int = MIN_INLIERS) -> dict:
    """Return {str(path): group_id} using the cached scores, the threshold and extra links."""
    data = load_or_build_scores(paths)
    extra = load_extra_links(paths)
    ids = groups_from_scores(len(paths), data["scores"], min_inliers, extra)
    sizes = np.bincount(ids)
    print(f"Groups at {min_inliers} inliers (+{len(extra)} extra links): {len(sizes)} | images in multi-image groups: "
          f"{int(sizes[sizes > 1].sum())} | largest group: {int(sizes.max())}")
    return {str(Path(p)): int(g) for p, g in zip(paths, ids)}


def main() -> None:
    from dataset import build_index
    from train import DEFAULT_DATA_ROOT

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    args = parser.parse_args()

    paths = [p for p, _ in build_index(args.data_root)]
    data = load_or_build_scores(paths)
    scores = np.array([s for _, _, s in data["scores"]])
    print(f"\nStored pair scores: {len(scores)} (pairs with at least {STORE_MIN} inliers)")
    print("Inlier distribution (count of pairs by score range):")
    for lo, hi in [(5, 12), (12, 20), (20, 30), (30, 40), (40, 60), (60, 100), (100, 10_000)]:
        print(f"  {lo:>4}-{hi if hi < 10_000 else '+':<5} {int(((scores >= lo) & (scores < hi)).sum())}")

    print("\nGrouping at different thresholds:")
    print(f"{'min inliers':>12} {'groups':>8} {'grouped images':>15} {'largest group':>14}")
    for t in [12, 20, 30, 40, 60, 80, 100]:
        ids = groups_from_scores(len(paths), data["scores"], t)
        sizes = np.bincount(ids)
        print(f"{t:>12} {len(sizes):>8} {int(sizes[sizes > 1].sum()):>15} {int(sizes.max()):>14}")
    print(f"\nCurrent MIN_INLIERS = {MIN_INLIERS}. Edit it in src/near_copy.py if another value fits better.")


if __name__ == "__main__":
    main()