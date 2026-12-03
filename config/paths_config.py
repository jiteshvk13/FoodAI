from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


# Artifacts Directory

ARTIFACTS_DIR = ROOT_DIR / "artifacts"

# Logs DIrectory
LOGS_DIR = ROOT_DIR / "logs"

DATA_DIR = ROOT_DIR / "data"

RAW_DATA_DIR = ARTIFACTS_DIR / "data" / "raw"
INTERIM_DATA_DIR = ARTIFACTS_DIR / "data" / "interim"
PROCESSED_DATA_DIR = ARTIFACTS_DIR / "data" / "processed"

DATASET_DIR = RAW_DATA_DIR / "extracted" / "food-101" / "food-101"
IMAGES_DIR = DATASET_DIR / "images"
META_DIR = DATASET_DIR / "meta"

TRAIN_FILE = META_DIR / "train.txt"
TEST_FILE = META_DIR / "test.txt"

# Nutrition Directory
NUTRITION_PDF_PATH = ARTIFACTS_DIR / "data" / "nutrition.pdf"
# Model Directories
MODEL_DIR = ARTIFACTS_DIR / "models"
CNN_MODEL_DIR = MODEL_DIR / "cnn"
TRANSFER_MODEL_DIR = MODEL_DIR / "transfer_learning"

# Evaluation
METRICS_DIR = ARTIFACTS_DIR / "metrics"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
