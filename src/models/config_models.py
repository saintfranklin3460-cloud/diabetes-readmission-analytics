"""Configuration for Module 4 predictive modeling."""

from src.config import FINAL_DATA_PARQUET, PROJECT_ROOT, FEATURE_SPEC

SEED = 42
TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15
CV_FOLDS = 5
SCORING = "average_precision"
BETA = 2.0
MIN_PRECISION = 0.15

DATA_PATH = FINAL_DATA_PARQUET
FEATURE_SPEC_PATH = FEATURE_SPEC
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports" / "module4"
METRICS_DIR = REPORT_DIR / "metrics"
FIGURES_DIR = REPORT_DIR / "figures"
SPLIT_INDICES_PATH = MODEL_DIR / "split_indices.json"
LEAKAGE_REPORT_PATH = METRICS_DIR / "leakage_checks.json"
MLFLOW_TRACKING_URI = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
MLFLOW_EXPERIMENT = "module4_readmission_model"
