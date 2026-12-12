"""Check that everything is installed and the data is in the right place.

Usage:  python scripts/check_setup.py
"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

ok = True


def check(label, passed, hint=""):
    global ok
    print(f"[{'OK' if passed else '!!'}] {label}" + ("" if passed else f"\n     -> {hint}"))
    ok &= passed


print(f"Python {sys.version.split()[0]}")
check("Python 3.10 or newer", sys.version_info >= (3, 10), "Install Python 3.10-3.12")

for mod in ["torch", "torchvision", "streamlit", "pandas", "sklearn", "PIL", "cv2"]:
    try:
        m = importlib.import_module(mod)
        check(f"{mod} {getattr(m, '__version__', '')}", True)
    except ImportError:
        check(mod, False, "pip install -r requirements.txt")

try:
    import torch
    dev = "CUDA GPU" if torch.cuda.is_available() else (
        "Apple GPU (mps)" if torch.backends.mps.is_available() else "CPU only (training is slower)")
    print(f"     training device: {dev}")
except ImportError:
    pass

# Image data
try:
    from src.dataset_utils import load_splits, summary
    tr, va, te = load_splits(config.IMAGE_DATASET_DIR, config.IMAGE_CLASSES,
                             config.VAL_SPLIT, config.TEST_SPLIT, config.SEED)
    check("Image dataset found", len(tr) > 0)
    for name, items in [("train", tr), ("val", va), ("test", te)]:
        print("     " + summary(name, items, config.IMAGE_CLASSES))
except Exception as e:  # noqa: BLE001
    check("Image dataset found", False, f"{e}")

# Product data
if config.PRODUCTS_CSV.exists():
    from src.recommender import load_products
    df, _ = load_products()
    check(f"Product data: cosmetics.csv ({len(df)} usable products)", len(df) > 0)
else:
    check("Product data: cosmetics.csv", False,
          f"Put cosmetics.csv in {config.DATA_DIR} (the app uses the small sample until then)")

check("Trained model", config.MODEL_PATH.exists(), "Run: python -m src.train")

print("\nAll good!" if ok else "\nFix the items marked !! above.")
