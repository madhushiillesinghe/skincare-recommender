"""Train the skin-type image model.

Usage (from the project folder):
    python -m src.train                      # use defaults from config.py
    python -m src.train --epochs 25 --batch-size 16
    python -m src.train --data path/to/skin_images

Phase 1: train only the new classifier head (backbone frozen) - fast.
Phase 2: unfreeze everything and fine-tune with a small learning rate.
The best model (highest validation accuracy) is saved to models/.
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Dataset

import config
from src.dataset_utils import load_splits, summary
from src.model import (build_model, eval_transforms, freeze_backbone,
                       save_checkpoint, train_transforms)


class SkinDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, correct, loss_sum = 0, 0, 0.0
    all_pred, all_true = [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            pred = out.argmax(1)
            loss_sum += loss.item() * x.size(0)
            correct += (pred == y).sum().item()
            total += x.size(0)
            all_pred += pred.cpu().tolist()
            all_true += y.cpu().tolist()
    return loss_sum / max(total, 1), correct / max(total, 1), all_true, all_pred


def main():
    ap = argparse.ArgumentParser(description="Train the skin type classifier")
    ap.add_argument("--data", default=str(config.IMAGE_DATASET_DIR))
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--head-epochs", type=int, default=None,
                    help="epochs for phase 1 (default: a third of --epochs)")
    ap.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    ap.add_argument("--fine-tune-lr", type=float, default=config.FINE_TUNE_LR)
    ap.add_argument("--patience", type=int, default=5,
                    help="stop if validation accuracy does not improve")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-pretrained", action="store_true",
                    help="start from random weights (only for offline testing)")
    args = ap.parse_args()

    set_seed(config.SEED)
    classes = config.IMAGE_CLASSES
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    train_items, val_items, test_items = load_splits(
        args.data, classes, config.VAL_SPLIT, config.TEST_SPLIT, config.SEED)
    print(summary("train", train_items, classes))
    print(summary("val", val_items, classes))
    print(summary("test", test_items, classes))

    size = config.IMAGE_SIZE
    train_dl = DataLoader(SkinDataset(train_items, train_transforms(size)),
                          batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers)
    val_dl = DataLoader(SkinDataset(val_items, eval_transforms(size)),
                        batch_size=args.batch_size, num_workers=args.workers)

    # Class weights: if one class has fewer images, its mistakes count more
    counts = np.bincount([l for _, l in train_items], minlength=len(classes))
    weights = torch.tensor(counts.sum() / (len(classes) * np.maximum(counts, 1)),
                           dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)

    model = build_model(len(classes), pretrained=not args.no_pretrained).to(device)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    head_epochs = args.head_epochs if args.head_epochs is not None else max(1, args.epochs // 3)
    history, best_acc, bad_epochs = [], -1.0, 0
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        if epoch == 1:
            freeze_backbone(model, True)
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
            print(f"\nPhase 1: training classifier head ({head_epochs} epochs)")
        if epoch == head_epochs + 1:
            freeze_backbone(model, False)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.fine_tune_lr,
                                          weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, args.epochs - head_epochs))
            bad_epochs = 0
            print("\nPhase 2: fine-tuning the whole network")

        tr_loss, tr_acc, _, _ = run_epoch(model, train_dl, criterion, device, optimizer)
        va_loss, va_acc, _, _ = run_epoch(model, val_dl, criterion, device)
        if epoch > head_epochs:
            scheduler.step()

        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc})
        flag = ""
        if va_acc > best_acc:
            best_acc, bad_epochs, flag = va_acc, 0, "  <- best, saved"
            save_checkpoint(config.MODEL_PATH, model, classes, size,
                            {"val_acc": va_acc, "epoch": epoch})
        else:
            bad_epochs += 1
        print(f"Epoch {epoch:>2}/{args.epochs}  train loss {tr_loss:.3f} acc {tr_acc:.3f}"
              f" | val loss {va_loss:.3f} acc {va_acc:.3f}{flag}")
        if epoch > head_epochs and bad_epochs >= args.patience:
            print(f"No improvement for {args.patience} epochs - stopping early.")
            break

    print(f"\nTraining time: {(time.time() - start) / 60:.1f} min. "
          f"Best validation accuracy: {best_acc:.3f}")

    # ---- Final test on images the model has never seen ----
    report = {}
    if test_items:
        from src.model import load_checkpoint
        best, _ = load_checkpoint(config.MODEL_PATH, device)
        test_dl = DataLoader(SkinDataset(test_items, eval_transforms(size)),
                             batch_size=args.batch_size, num_workers=args.workers)
        _, te_acc, y_true, y_pred = run_epoch(best, test_dl, criterion, device)
        print(f"\nTest accuracy: {te_acc:.3f}\n")
        print(classification_report(y_true, y_pred, labels=list(range(len(classes))),
                                    target_names=classes, zero_division=0))
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
        print("Confusion matrix (rows = true, columns = predicted):")
        print("          " + " ".join(f"{c:>7}" for c in classes))
        for c, row in zip(classes, cm):
            print(f"{c:>9} " + " ".join(f"{v:>7}" for v in row))
        report = {"test_acc": te_acc, "confusion_matrix": cm.tolist()}

    with open(config.MODELS_DIR / "training_history.json", "w") as f:
        json.dump({"history": history, "best_val_acc": best_acc, **report}, f, indent=2)
    _plot(history)
    print(f"\nModel saved to {config.MODEL_PATH}")


def _plot(history):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="validation")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, [h["train_acc"] for h in history], label="train")
    ax[1].plot(ep, [h["val_acc"] for h in history], label="validation")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(config.MODELS_DIR / "training_curves.png", dpi=110)


if __name__ == "__main__":
    main()
