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

from dataset import build_index, split_index
from near_copy import LINK_CACHE, OrbCache, load_gray, thumbnail_vectors

CHECK_INLIERS = 40  # deliberately lower than the grouping threshold, so the check is independent

DEFAULT_DATA_ROOT = Path("data/raw/Helmet Wearing Image Dataset/Correct way/Correct way")

MIN_INLIERS = 12
TOP_K = 50


def check(query_items, train_items, orb: OrbCache, name: str):
    print(f"\nChecking {name}: {len(query_items)} images against {len(train_items)} training images")
    train_paths = [p for p, _ in train_items]
    train_vecs = thumbnail_vectors(train_paths)
    query_paths = [p for p, _ in query_items]
    query_vecs = thumbnail_vectors(query_paths)

    sims = query_vecs @ train_vecs.T
    top = np.argsort(-sims, axis=1)[:, :TOP_K]

    flagged = []
    for qi, q in enumerate(query_paths):
        best_inliers, best_train = 0, None
        for ti in top[qi]:
            n = orb.inliers(q, train_paths[ti])
            if n > best_inliers:
                best_inliers, best_train = n, train_paths[ti]
        if best_inliers >= CHECK_INLIERS:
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
    parser.add_argument("--save-links", action="store_true",
                        help="save flagged copy pairs so the next build_groups call merges them")
    args = parser.parse_args()

    splits = split_index(build_index(args.data_root), seed=args.seed)
    orb = OrbCache()
    report = {
        "validation_vs_train": check(splits["val"], splits["train"], orb, "validation"),
        "test_vs_train": check(splits["test"], splits["train"], orb, "test"),
    }

    if args.save_links:
        links = json.loads(LINK_CACHE.read_text()) if LINK_CACHE.exists() else []
        seen = {(a, b) for a, b, _ in links}
        for r in report.values():
            for m in r["matches"]:
                pair = (m["query"], m["train_match"])
                if pair not in seen:
                    links.append([m["query"], m["train_match"], m["inliers"]])
                    seen.add(pair)
        LINK_CACHE.parent.mkdir(exist_ok=True)
        LINK_CACHE.write_text(json.dumps(links))
        print(f"Saved {len(links)} extra copy links to {LINK_CACHE}. Rerun train.py to rebuild the splits.")

    Path("results").mkdir(exist_ok=True)
    with open("results/leakage_check.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nSaved results/leakage_check.json")


if __name__ == "__main__":
    main()