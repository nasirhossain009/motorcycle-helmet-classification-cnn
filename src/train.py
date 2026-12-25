"""
Training loop for the Part B CNN.

Written by hand: forward pass, loss, backward pass, optimizer step,
validation each epoch, and early stopping on validation loss.
The test split is loaded by the dataset module but never used here.

Example:
    python src/train.py --model baseline
    python src/train.py --model batchnorm
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from dataset import load_all_splits
from model import MODEL_CONFIGS, build_model

DEFAULT_DATA_ROOT = Path("data/raw/Helmet Wearing Image Dataset/Correct way/Correct way")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_loader(images: np.ndarray, labels: np.ndarray, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    # NHWC numpy -> NCHW torch
    x = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()
    y = torch.from_numpy(labels)
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle, generator=gen)


def run_epoch(model, loader, criterion, device, optimizer=None):
    """One pass over a loader. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            if training:
                optimizer.zero_grad()
                loss.backward()      # backpropagation
                optimizer.step()     # parameter update
            total_loss += loss.item() * yb.size(0)
            correct += (logits.argmax(dim=1) == yb).sum().item()
            count += yb.size(0)
    return total_loss / count, correct / count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODEL_CONFIGS), required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5, help="early stopping patience (epochs)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0, help="use only N training images (smoke test)")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    splits = load_all_splits(args.data_root, seed=args.seed)
    train_x, train_y = splits["train"]
    val_x, val_y = splits["val"]
    if args.limit:
        keep = np.random.default_rng(args.seed).permutation(len(train_y))[: args.limit]
        train_x, train_y = train_x[keep], train_y[keep]

    train_loader = to_loader(train_x, train_y, args.batch_size, shuffle=True, seed=args.seed)
    val_loader = to_loader(val_x, val_y, args.batch_size, shuffle=False, seed=args.seed)

    model = build_model(args.model).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {args.model} | trainable parameters: {n_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(exist_ok=True)
    ckpt_path = ckpt_dir / f"{args.model}.pt"
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    history = []
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc,
        })
        print(f"Epoch {epoch:3d} | train loss {train_loss:.4f} acc {train_acc:.3f} "
              f"| val loss {val_loss:.4f} acc {val_acc:.3f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping at epoch {epoch} (best val loss {best_val_loss:.4f})")
                break

    with open(results_dir / f"{args.model}_history.json", "w") as f:
        json.dump({"config": vars(args) | {"data_root": str(args.data_root)},
                   "history": history}, f, indent=2, default=str)
    print(f"Best checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()