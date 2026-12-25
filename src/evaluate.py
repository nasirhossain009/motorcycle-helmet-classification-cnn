"""
Evaluation for the Part B CNN.

Run after train.py. Loads the best checkpoint, evaluates once on the
unseen test split, and saves metrics and figures to results/.

    python src/evaluate.py --model baseline
    python src/evaluate.py --model batchnorm
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix

from dataset import CLASS_NAMES, load_all_splits
from model import MODEL_CONFIGS, build_model
from train import DEFAULT_DATA_ROOT, to_loader


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    for xb, yb in loader:
        probs.append(torch.softmax(model(xb.to(device)), dim=1).cpu().numpy())
        labels.append(yb.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def plot_learning_curves(history, out_path: Path, title: str) -> None:
    epochs = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    ax[0].plot(epochs, [h["val_loss"] for h in history], label="validation")
    ax[0].set(title=f"{title}: loss", xlabel="epoch", ylabel="cross-entropy")
    ax[1].plot(epochs, [h["train_acc"] for h in history], label="train")
    ax[1].plot(epochs, [h["val_acc"] for h in history], label="validation")
    ax[1].set(title=f"{title}: accuracy", xlabel="epoch", ylabel="accuracy")
    for a in ax:
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_confusion(cm, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set(xticks=range(len(CLASS_NAMES)), yticks=range(len(CLASS_NAMES)),
           xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
           xlabel="predicted", ylabel="true", title=title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_filters(model, out_path: Path) -> None:
    """First-layer filters, each shown as an RGB 3x3 patch scaled to [0, 1]."""
    w = next(m for m in model.features if isinstance(m, nn.Conv2d)).weight.detach().cpu().numpy()
    w = w.transpose(0, 2, 3, 1)  # (out, kh, kw, in)
    n = w.shape[0]
    cols = 8
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.2, rows * 1.2))
    for i, ax in enumerate(np.ravel(axes)):
        ax.axis("off")
        if i < n:
            f = w[i]
            f = (f - f.min()) / (f.max() - f.min() + 1e-8)
            ax.imshow(f)
    fig.suptitle("First-layer learned filters")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


@torch.no_grad()
def plot_feature_maps(model, image: torch.Tensor, display_image, out_path: Path, device) -> None:
    """Activations after the first pooling layer for one image, first 8 channels."""
    captured = {}
    first_pool = next(m for m in model.features if isinstance(m, nn.MaxPool2d))
    handle = first_pool.register_forward_hook(lambda m, i, o: captured.update(out=o))
    model.eval()
    model(image.unsqueeze(0).to(device))
    handle.remove()
    maps = captured["out"][0].cpu().numpy()[:8]

    fig, axes = plt.subplots(1, 9, figsize=(16, 2.4))
    axes[0].imshow(display_image)
    axes[0].set_title("input", fontsize=9)
    for i, ax in enumerate(axes[1:]):
        if i < len(maps):
            ax.imshow(maps[i], cmap="viridis")
            ax.set_title(f"ch {i}", fontsize=9)
    for ax in axes:
        ax.axis("off")
    fig.suptitle("Feature maps after first pooling layer")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_mistakes(images_nhwc, labels, preds, out_path: Path, max_items: int = 8) -> None:
    wrong = np.where(labels != preds)[0][:max_items]
    if len(wrong) == 0:
        return
    cols = 4
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.6))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, idx in zip(np.ravel(axes), wrong):
        ax.imshow(images_nhwc[idx])
        ax.set_title(f"true: {CLASS_NAMES[labels[idx]]}\npred: {CLASS_NAMES[preds[idx]]}", fontsize=8)
    fig.suptitle("Misclassified test images")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODEL_CONFIGS), required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    splits = load_all_splits(args.data_root, seed=args.seed)
    test_x, test_y = splits["test"]
    # Undo normalization so the figures show natural colors.
    mean, std = splits["stats"]["mean"], splits["stats"]["std"]
    display_x = np.clip(test_x * std + mean, 0.0, 1.0)
    loader = to_loader(test_x, test_y, args.batch_size, shuffle=False, seed=args.seed)

    model = build_model(args.model).to(device)
    model.load_state_dict(torch.load(f"checkpoints/{args.model}.pt", map_location=device))

    probs, labels = predict(model, loader, device)
    preds = probs.argmax(axis=1)
    accuracy = float((preds == labels).mean())
    cm = confusion_matrix(labels, preds, labels=range(len(CLASS_NAMES)))
    report = classification_report(labels, preds, target_names=CLASS_NAMES, output_dict=True)

    print(f"Test accuracy ({args.model}): {accuracy:.4f}  (n = {len(labels)})")
    print(classification_report(labels, preds, target_names=CLASS_NAMES))

    metrics = {"model": args.model, "test_accuracy": accuracy, "n_test": int(len(labels)),
               "confusion_matrix": cm.tolist(), "classification_report": report}
    with open(results_dir / f"{args.model}_test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    history_path = results_dir / f"{args.model}_history.json"
    if history_path.exists():
        with open(history_path) as f:
            history = json.load(f)["history"]
        plot_learning_curves(history, results_dir / f"{args.model}_learning_curves.png", args.model)

    plot_confusion(cm, results_dir / f"{args.model}_confusion_matrix.png", f"{args.model} (test)")
    plot_filters(model, results_dir / f"{args.model}_filters.png")
    plot_feature_maps(model, torch.from_numpy(test_x[0]).permute(2, 0, 1).float(),
                      display_x[0], results_dir / f"{args.model}_feature_maps.png", device)
    plot_mistakes(display_x, labels, preds, results_dir / f"{args.model}_mistakes.png")
    print(f"Saved metrics and figures to {results_dir}/")


if __name__ == "__main__":
    main()