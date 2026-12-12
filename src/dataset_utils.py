"""Find and load the skin-type image dataset.

Works with two folder layouts:

Layout A (already split, like the Kaggle "Oily, Dry and Normal Skin Types" dataset):
    skin_images/<any sub folder>/train/{dry,normal,oily}/*.jpg
    skin_images/<any sub folder>/valid/{dry,normal,oily}/*.jpg
    skin_images/<any sub folder>/test/{dry,normal,oily}/*.jpg

Layout B (not split - we split it for you):
    skin_images/{dry,normal,oily}/*.jpg
"""
from __future__ import annotations

import random
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_NAMES = {
    "train": ["train", "training"],
    "val": ["valid", "val", "validation"],
    "test": ["test", "testing"],
}


def _images_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS)


def _find_dir(root: Path, names: list[str]) -> Path | None:
    for p in sorted(root.rglob("*")):
        if p.is_dir() and p.name.lower() in names:
            return p
    return None


def _collect(split_dir: Path, classes: list[str]) -> list[tuple[Path, int]]:
    items = []
    for sub in split_dir.iterdir():
        if sub.is_dir() and sub.name.lower() in classes:
            label = classes.index(sub.name.lower())
            items += [(img, label) for img in _images_in(sub)]
    return items


def find_class_root(root: Path, classes: list[str]) -> Path | None:
    """Find the first folder that directly contains all class folders."""
    for p in [root, *sorted(root.rglob("*"))]:
        if p.is_dir():
            names = {c.name.lower() for c in p.iterdir() if c.is_dir()}
            if all(c in names for c in classes):
                return p
    return None


def load_splits(root: Path, classes: list[str], val_split: float,
                test_split: float, seed: int):
    """Return (train, val, test) lists of (image_path, label_index)."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(
            f"Image dataset folder not found: {root}\n"
            "Download the dataset and unzip it there (README step 4).")

    train_dir = _find_dir(root, SPLIT_NAMES["train"])
    if train_dir is not None:
        train = _collect(train_dir, classes)
        parent = train_dir.parent
        val_dir = _find_dir(parent, SPLIT_NAMES["val"])
        test_dir = _find_dir(parent, SPLIT_NAMES["test"])
        val = _collect(val_dir, classes) if val_dir else []
        test = _collect(test_dir, classes) if test_dir else []
        if not val:  # no validation folder -> take some of train
            train, val = _split(train, val_split, seed)
        if train:
            return train, val, test

    class_root = find_class_root(root, classes)
    if class_root is None:
        raise FileNotFoundError(
            f"Could not find class folders {classes} inside {root}.")
    items = _collect(class_root, classes)
    rest, test = _split(items, test_split, seed)
    train, val = _split(rest, val_split / (1 - test_split), seed)
    return train, val, test


def _split(items, frac, seed):
    """Stratified split: keeps the class balance the same in both parts."""
    rng = random.Random(seed)
    by_label: dict[int, list] = {}
    for it in items:
        by_label.setdefault(it[1], []).append(it)
    a, b = [], []
    for group in by_label.values():
        rng.shuffle(group)
        n = max(1, int(len(group) * frac)) if len(group) > 1 else 0
        b += group[:n]
        a += group[n:]
    rng.shuffle(a)
    rng.shuffle(b)
    return a, b


def summary(name: str, items, classes) -> str:
    counts = {c: 0 for c in classes}
    for _, label in items:
        counts[classes[label]] += 1
    parts = ", ".join(f"{k}={v}" for k, v in counts.items())
    return f"{name:<6} {len(items):>5} images  ({parts})"
