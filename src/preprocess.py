"""
Image Preprocessing Module

This file will handle:

1. Loading images
2. Resizing images to 96x96 pixels
3. Converting images to RGB
4. Normalizing pixel values
5. Preparing images for CNN input
"""

from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_SIZE = 96


def load_image(path: Path, size: int = DEFAULT_SIZE) -> np.ndarray:
    with Image.open(path) as img:
        img = img.convert("RGB").resize((size, size), Image.BILINEAR)
        return np.asarray(img, dtype=np.float32) / 255.0


def compute_channel_stats(images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = images.mean(axis=(0, 1, 2))
    std = images.std(axis=(0, 1, 2))
    return mean.astype(np.float32), std.astype(np.float32)


def normalize(images: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((images - mean) / (std + 1e-7)).astype(np.float32)