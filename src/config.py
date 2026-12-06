"""
config.py - all the settings of the project in ONE place.

Use it in another script:  from config import TRAIN_PATH, TARGET
"""

from pathlib import Path

# ---------- Paths ----------
# this file -> src/ -> the project root (works from any folder)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"
CLEANED_DIR = PROJECT_ROOT / "data" / "cleaned"
TRAIN_PATH = CLEANED_DIR / "train.csv"
TEST_PATH = CLEANED_DIR / "test.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"

# What the deployed app needs (in Git, small): a copy of the @champion model + a small test sample
CHAMPION_DIR = PROJECT_ROOT / "models" / "champion"
CHAMPION_INFO_PATH = CHAMPION_DIR / "info.json"   # model_name, threshold, version
SAMPLE_PATH = PROJECT_ROOT / "data" / "sample" / "test_sample.csv"
SAMPLE_SIZE = 2000   # all the test frauds + normal rows up to 2000

# ---------- Data ----------
TARGET = "Class"   # 1 = fraud, 0 = normal
DROP_COLUMNS = ["Time", "V13", "V15", "V22", "V23", "V24", "V25", "V26"]   # notebook 02
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ---------- Training ----------
CV_FOLDS = 5
SCORING = "average_precision"   # = PR-AUC

# ---------- Evaluation ----------
# Business decision: a missed fraud costs more than a false alarm
MIN_PRECISION = 0.7   # at least 70% of the alerts must be real frauds

# ---------- MLflow ----------
MLFLOW_TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
EXPERIMENT_NAME = "fraud-detection"
REGISTERED_MODEL_NAME = "fraud-detector"
CHAMPION_ALIAS = "champion"   # the registered version that predict.py and the app use


# Runs only with: uv run src/config.py (not on "from config import ...")
if __name__ == "__main__":
    print("Project root:", PROJECT_ROOT)
    print("Raw data:", RAW_DATA_PATH, "-> exists:", RAW_DATA_PATH.exists())
    print("Train data:", TRAIN_PATH, "-> exists:", TRAIN_PATH.exists())
    print("Test data:", TEST_PATH, "-> exists:", TEST_PATH.exists())
    print("MLflow:", MLFLOW_TRACKING_URI)
