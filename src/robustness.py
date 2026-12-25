"""
Robustness analysis (brief item: failure / robustness).

Measures test accuracy when the test images are degraded with noise, blur,
rotation or brightness changes. Perturbations are applied to the displayed
image and then normalized with the training statistics, the same way as the
clean data.

    python src/robustness.py --model baseline
    python src/robustness.py --model batchnorm
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from dataset import CLASS_NAMES, load_all_splits
from evaluate import predict
from model import MODEL_CONFIGS, build_model
from preprocess import normalize
from train import DEFAULT_DATA_ROOT, to_loader

# Each perturbation with the levels to test. The first level is the clean image.
PERTURBATIONS = {
    "noise (std)": ("noise", [0.0, 0.05, 0.10, 0.20]),
    "blur (kernel px)": ("blur", [1, 3, 5, 7]),
    "rotation (degrees)": ("rotate", [0, 10, 20, 30]),
    "brightness (factor)": ("brightness", [1.0, 0.7, 0.5, 1.3]),
}


def perturb(display: np.ndarray, kind: str, level, seed: int) -> np.ndarray:
    """display: (N, H, W, 3) float32 in [0, 1]. Returns perturbed images in [0, 1]."""
    x = torch.from_numpy(display).permute(0, 3, 1, 2).float()
    if kind == "noise":
        gen = torch.Generator().manual_seed(seed)
        x = x + torch.randn(x.shape, generator=gen) * float(level)
    elif kind == "blur":
        k = int(level)
        if k > 1:
            x = F.avg_pool2d(x, kernel_size=k, stride=1, padding=k // 2, count_include_pad=False)
    elif kind == "rotate":
        x = torch.stack([TF.rotate(img, angle=float(level)) for img in x])
    elif kind == "brightness":
        x = x * float(level)
    x = x.clamp(0.0, 1.0)
    return x.permute(0, 2, 3, 1).numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODEL_CONFIGS), required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = load_all_splits(args.data_root, seed=args.seed)
    test_x, test_y = splits["test"]
    mean, std = splits["stats"]["mean"], splits["stats"]["std"]
    display_x = np.clip(test_x * std + mean, 0.0, 1.0)

    model = build_model(args.model).to(device)
    model.load_state_dict(torch.load(f"checkpoints/{args.model}.pt", map_location=device))

    results = {}
    for label, (kind, levels) in PERTURBATIONS.items():
        results[label] = {}
        for level in levels:
            perturbed = perturb(display_x, kind, level, seed=args.seed)
            normalized = normalize(perturbed, mean, std)
            loader = to_loader(normalized, test_y, batch_size=64, shuffle=False, seed=args.seed)
            probs, labels = predict(model, loader, device)
            acc = float((probs.argmax(axis=1) == labels).mean())
            results[label][str(level)] = acc
            print(f"{label:<22} level={level!s:<5} accuracy={acc:.4f}")

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / f"{args.model}_robustness.json", "w") as f:
        json.dump(results, f, indent=2)

    fig, axes = plt.subplots(1, len(PERTURBATIONS), figsize=(4 * len(PERTURBATIONS), 3.5))
    for ax, (label, levels) in zip(axes, results.items()):
        ax.plot(list(levels.keys()), list(levels.values()), marker="o")
        ax.set(title=label, ylim=(0, 1), ylabel="test accuracy")
        ax.tick_params(axis="x", rotation=0)
        ax.grid(alpha=0.3)
    fig.suptitle(f"Robustness: {args.model}")
    fig.tight_layout()
    fig.savefig(results_dir / f"{args.model}_robustness.png", dpi=120)
    plt.close(fig)
    print(f"Saved results to {results_dir}/")


if __name__ == "__main__":
    main()