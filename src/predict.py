"""Predict skin type from a photo.

CLI:  python -m src.predict path/to/face.jpg
"""
from __future__ import annotations

import sys
from functools import lru_cache

import numpy as np
from PIL import Image

import config


def crop_face(img: Image.Image) -> tuple[Image.Image, bool]:
    """Crop to the largest face if OpenCV finds one; otherwise return the photo."""
    try:
        import cv2
    except ImportError:
        return img, False
    try:
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    except AttributeError:
        return img, False
    if cascade.empty():  # face file missing in this OpenCV build
        return img, False
    arr = np.array(img.convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                     minSize=(80, 80))
    if len(faces) == 0:
        return img, False
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    pad = int(0.15 * max(w, h))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(arr.shape[1], x + w + pad), min(arr.shape[0], y + h + pad)
    return img.crop((x0, y0, x1, y1)), True


@lru_cache(maxsize=1)
def _load():
    import torch
    from src.model import eval_transforms, load_checkpoint
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained model at {config.MODEL_PATH}. Run: python -m src.train")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_checkpoint(config.MODEL_PATH, device)
    return model, ckpt["classes"], eval_transforms(ckpt["image_size"]), device


def model_available() -> bool:
    return config.MODEL_PATH.exists()


def predict_image(img: Image.Image, use_face_crop: bool = True) -> dict:
    """Return {'skin_type', 'confidence', 'probabilities', 'face_found'}."""
    import torch
    model, classes, tf, device = _load()
    img = img.convert("RGB")
    face_found = False
    if use_face_crop:
        img, face_found = crop_face(img)
    x = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        # average the photo and its mirror image for a steadier answer
        logits = model(x) + model(torch.flip(x, dims=[3]))
        probs = torch.softmax(logits / 2, dim=1)[0].cpu().numpy()
    best = int(probs.argmax())
    return {
        "skin_type": classes[best],
        "confidence": float(probs[best]),
        "probabilities": {c: float(p) for c, p in zip(classes, probs)},
        "face_found": face_found,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m src.predict path/to/photo.jpg")
        sys.exit(1)
    result = predict_image(Image.open(sys.argv[1]))
    print(f"Skin type: {result['skin_type']}  (confidence {result['confidence']:.0%})")
    for c, p in sorted(result["probabilities"].items(), key=lambda kv: -kv[1]):
        print(f"  {c:<8} {p:.1%}")
