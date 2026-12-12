"""Central settings for the Skin Care Recommender project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---------- Data paths ----------
DATA_DIR = ROOT / "data"
# Put the Kaggle image dataset here (see README, step 4)
IMAGE_DATASET_DIR = DATA_DIR / "skin_images"
# Put the Kaggle cosmetics.csv here (see README, step 4)
PRODUCTS_CSV = DATA_DIR / "cosmetics.csv"
# Small built-in catalogue so the app works before you download the real one
SAMPLE_PRODUCTS_CSV = DATA_DIR / "sample_products.csv"

# ---------- Model ----------
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "skin_type_model.pt"
IMAGE_SIZE = 224
# The image dataset has these 3 classes (folder names, lower case)
IMAGE_CLASSES = ["dry", "normal", "oily"]

# ---------- Training defaults ----------
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-3
FINE_TUNE_LR = 1e-4
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
SEED = 42

# ---------- Skin types used by the recommender ----------
SKIN_TYPES = ["combination", "dry", "normal", "oily", "sensitive"]
