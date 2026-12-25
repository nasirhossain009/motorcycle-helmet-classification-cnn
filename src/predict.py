"""
Inference demo: predict the helmet type for one or more images.

    python src/predict.py --model baseline "path/to/image.jpg"
    python src/predict.py --model batchnorm img1.jpg img2.jpg

Use photos that were not in the dataset. Images from the dataset were
seen during training, so the prediction will look too good.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from dataset import CLASS_NAMES, load_all_splits
from model import MODEL_CONFIGS, build_model
from preprocess import DEFAULT_SIZE, load_image, normalize
from train import DEFAULT_DATA_ROOT

STATS_PATH = Path("checkpoints/train_stats.npz")


def get_stats(data_root: Path, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Training-set mean and std. Cached on first use so the demo starts quickly."""
    if STATS_PATH.exists():
        s = np.load(STATS_PATH)
        return s["mean"], s["std"]
    print("Computing training-set statistics (one time, takes a few minutes)...")
    stats = load_all_splits(data_root, seed=seed)["stats"]
    STATS_PATH.parent.mkdir(exist_ok=True)
    np.savez(STATS_PATH, mean=stats["mean"], std=stats["std"])
    return stats["mean"], stats["std"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODEL_CONFIGS), required=True)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cpu"
    mean, std = get_stats(args.data_root, args.seed)

    model = build_model(args.model).to(device)
    model.load_state_dict(torch.load(f"checkpoints/{args.model}.pt", map_location=device))
    model.eval()

    for path in args.images:
        x = normalize(load_image(path, DEFAULT_SIZE), mean, std)
        tensor = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)[0].numpy()
        best = int(probs.argmax())
        print(f"\n{path.name}")
        print(f"  Prediction: {CLASS_NAMES[best]} ({probs[best]:.1%})")
        for name, p in zip(CLASS_NAMES, probs):
            print(f"    {name:<10} {p:.1%}")


if __name__ == "__main__":
    main()