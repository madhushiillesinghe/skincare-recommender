"""Download both Kaggle datasets into data/.

Usage (PowerShell):
    $env:KAGGLE_API_TOKEN="KGAT_..."        # your token from kaggle.com -> Settings -> API
    python scripts/download_data.py

Usage (Command Prompt):   set KAGGLE_API_TOKEN=KGAT_...
Usage (macOS / Linux):    export KAGGLE_API_TOKEN=KGAT_...

Instead of the variable you can save the token in ~/.kaggle/access_token
(Windows: C:\\Users\\<you>\\.kaggle\\access_token). An old kaggle.json also works.

If a dataset name changed:
    python scripts/download_data.py --images <owner/dataset-name>
"""
import argparse
import os
import shutil
import subprocess
import sys
import traceback
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

IMAGE_DATASET = "shakyadissanayake/oily-dry-and-normal-skin-types-dataset"
PRODUCT_DATASET = "kingabzpro/cosmetics-datasets"


def token_found() -> bool:
    home = Path.home() / ".kaggle"
    return bool(os.environ.get("KAGGLE_API_TOKEN")
                or (home / "access_token").exists()
                or (home / "kaggle.json").exists()
                or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")))


def download_with_kagglehub(handle: str, dest: Path) -> None:
    import kagglehub
    path = Path(kagglehub.dataset_download(handle, force_download=True))
    dest.mkdir(parents=True, exist_ok=True)
    for item in path.iterdir():
        target = dest / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)


def download_with_cli(handle: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "kaggle", "datasets", "download",
                    "-d", handle, "-p", str(dest), "--unzip"], check=True)


def download(handle: str, dest: Path) -> None:
    errors = []
    for name, fn in [("kagglehub", download_with_kagglehub), ("kaggle CLI", download_with_cli)]:
        try:
            print(f"  trying {name} ...")
            fn(handle, dest)
            return
        except Exception as e:  # noqa: BLE001
            errors.append(f"--- {name} ---\n{traceback.format_exc()}")
            print(f"  {name} failed: {type(e).__name__}: {e}")
    print("\nBoth download methods failed. Full errors:\n")
    print("\n".join(errors))
    print("Common fixes:\n"
          "  401 / Unauthorized -> token wrong or expired: make a new one on kaggle.com\n"
          "  404 / Not found    -> dataset name changed: use --images owner/name\n"
          "  ModuleNotFound     -> pip install --upgrade kagglehub kaggle\n"
          "Or download the zips in your browser (README step 4, option B).")
    sys.exit(1)


def unzip_inner(folder: Path) -> None:
    """Some datasets contain another zip inside - unzip those too."""
    for z in list(folder.rglob("*.zip")):
        print(f"  unzipping {z.name} ...")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(z.parent)
        z.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=IMAGE_DATASET, help="Kaggle image dataset id")
    ap.add_argument("--products", default=PRODUCT_DATASET, help="Kaggle product dataset id")
    args = ap.parse_args()

    if not token_found():
        sys.exit("No Kaggle token found.\n"
                 "PowerShell:       $env:KAGGLE_API_TOKEN=\"KGAT_...\"\n"
                 "Command Prompt:   set KAGGLE_API_TOKEN=KGAT_...\n"
                 "macOS / Linux:    export KAGGLE_API_TOKEN=KGAT_...\n"
                 "Run that line, then run this script again in the SAME terminal.")

    config.DATA_DIR.mkdir(exist_ok=True)

    print(f"[1/2] Downloading skin images: {args.images} (~130 MB, please wait)")
    download(args.images, config.IMAGE_DATASET_DIR)
    unzip_inner(config.IMAGE_DATASET_DIR)

    print(f"[2/2] Downloading products: {args.products}")
    tmp = config.DATA_DIR / "_cosmetics_tmp"
    download(args.products, tmp)
    unzip_inner(tmp)
    csv = next(tmp.rglob("cosmetics.csv"), None) or next(tmp.rglob("*.csv"), None)
    if csv is None:
        sys.exit(f"No CSV file found in the product download ({tmp}).")
    shutil.move(str(csv), config.PRODUCTS_CSV)
    shutil.rmtree(tmp, ignore_errors=True)

    n_imgs = sum(1 for p in config.IMAGE_DATASET_DIR.rglob("*")
                 if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"})
    print("\nDone.")
    print(f"  Images   -> {config.IMAGE_DATASET_DIR}  ({n_imgs} image files)")
    print(f"  Products -> {config.PRODUCTS_CSV}")
    print("Next: python scripts/check_setup.py")


if __name__ == "__main__":
    main()
