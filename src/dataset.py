"""
Dataset Module

1. Find labelled images in the raw dataset folder
2. Split into train / validation / test with a fixed seed
3. Keep near-duplicate images (from find_breaks.py hashing) in the same split
4. Load split arrays, normalized with training-set statistics only
"""
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from preprocess import DEFAULT_SIZE, compute_channel_stats, load_image, normalize

# Map each class label to the folder name that holds its images.
# Edit these to match the folders you see after unzipping the dataset.
CLASS_FOLDERS = {
    "full_face": "Full-Face Helmet 3445",
    "half_face": "Half-Face Helmet 3445",
    "off_road": "Off-Road Helmet 3445",
}
CLASS_NAMES = list(CLASS_FOLDERS.keys())
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def build_index(data_root: Path) -> list[tuple[Path, int]]:
    """Return (image_path, label_index) for every image under the class folders."""
    index = []
    for label, class_name in enumerate(CLASS_NAMES):
        folder = data_root / CLASS_FOLDERS[class_name]
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing class folder: {folder}")
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() in IMAGE_EXTENSIONS:
                index.append((f, label))
    if not index:
        raise RuntimeError(f"No images found under {data_root}")
    return index


def compute_groups(paths: list[Path]) -> np.ndarray:
    """
    Group id per image. Near-copies (crops, brightness changes, grayscale,
    consecutive frames) share an id, so they always land in the same split.
    """
    from near_copy import load_or_build_groups
    mapping = load_or_build_groups(paths)
    ids = {}
    return np.array([ids.setdefault(mapping[str(p)], len(ids)) for p in paths], dtype=int)


def split_index(
    index: list[tuple[Path, int]],
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> dict[str, list[tuple[Path, int]]]:
    """Group-aware, class-stratified train/val/test split."""
    paths = [p for p, _ in index]
    labels = np.array([y for _, y in index])
    groups = compute_groups(paths)

    # First hold out the test set, grouped so duplicates stay together.
    outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_idx, test_idx = next(outer.split(paths, labels, groups))

    # Then split the remainder into train and validation, again grouped.
    val_fraction = val_size / (1 - test_size)
    inner = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    tv_paths = [paths[i] for i in trainval_idx]
    tv_labels = labels[trainval_idx]
    tv_groups = groups[trainval_idx]
    tr_rel, val_rel = next(inner.split(tv_paths, tv_labels, tv_groups))

    return {
        "train": [index[trainval_idx[i]] for i in tr_rel],
        "val": [index[trainval_idx[i]] for i in val_rel],
        "test": [index[i] for i in test_idx],
    }


def load_split(
    items: list[tuple[Path, int]], size: int = DEFAULT_SIZE
) -> tuple[np.ndarray, np.ndarray]:
    """Load images as an (N, H, W, 3) float32 array and labels as (N,) int64."""
    images = np.stack([load_image(p, size) for p, _ in items])
    labels = np.array([y for _, y in items], dtype=np.int64)
    return images, labels


def load_all_splits(data_root: Path, size: int = DEFAULT_SIZE, seed: int = 42):
    """
    Build splits, then normalize every split with statistics from the
    training set only, so no information leaks from validation or test.
    """
    splits = split_index(build_index(data_root), seed=seed)
    raw = {name: load_split(items, size) for name, items in splits.items()}

    mean, std = compute_channel_stats(raw["train"][0])
    out = {}
    for name, (images, labels) in raw.items():
        out[name] = (normalize(images, mean, std), labels)
    out["stats"] = {"mean": mean, "std": std}
    return out