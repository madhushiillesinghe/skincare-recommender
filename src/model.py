"""The skin-type image classifier: EfficientNet-B0 with a new 3-class head.

Transfer learning: we start from a network pre-trained on ImageNet
(it already knows edges, textures, shine) and teach only the last part
to tell dry / normal / oily skin apart. This works well with small datasets.
"""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models, transforms

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


def freeze_backbone(model: nn.Module, freeze: bool = True) -> None:
    for p in model.features.parameters():
        p.requires_grad = not freeze


def train_transforms(size: int):
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        # Small colour changes only: shine and colour carry the skin-type signal
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def eval_transforms(size: int):
    return transforms.Compose([
        transforms.Resize(int(size * 1.14)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def save_checkpoint(path, model, classes, image_size, metrics=None):
    torch.save({
        "state_dict": model.state_dict(),
        "classes": classes,
        "image_size": image_size,
        "arch": "efficientnet_b0",
        "metrics": metrics or {},
    }, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt
