"""Central configuration for the Module 3 data pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REPORTS_DIR = DATA_DIR / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"

RAW_DIABETIC_DATA = RAW_DATA_DIR / "diabetic_data.csv"
RAW_IDS_MAPPING = RAW_DATA_DIR / "IDS_mapping.csv"
FINAL_DATA_PARQUET = PROCESSED_DATA_DIR / "readmission_clean.parquet"
FINAL_DATA_CSV = PROCESSED_DATA_DIR / "readmission_clean.csv"
FEATURE_SPEC = PROCESSED_DATA_DIR / "feature_spec.json"
LINEAGE_JSON = PROCESSED_DATA_DIR / "lineage.json"
CHECKSUMS_FILE = RAW_DATA_DIR / "CHECKSUMS.json"
CLEANING_REPORT = REPORTS_DIR / "cleaning_report.json"
MISSINGNESS_REPORT = REPORTS_DIR / "missingness.csv"
BIAS_REPORT_JSON = REPORTS_DIR / "bias_report.json"
BIAS_REPORT_CSV = REPORTS_DIR / "bias_report.csv"
PROFILE_REPORT = REPORTS_DIR / "profile.html"
RUN_SUMMARY = REPORTS_DIR / "run_summary.json"
PRIVACY_AUDIT_LOG = LOGS_DIR / "privacy_audit.log"
ACCESS_ROLES_FILE = PROJECT_ROOT / "governance" / "access_roles.yaml"

UCI_DIABETIC_DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "00296/diabetic_data.csv"
)
UCI_IDS_MAPPING_URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)

RAW_EXPECTED_SHAPE = (101_766, 50)
RAW_ROW_MIN = 100_000
RAW_ROW_MAX = 102_000
MODEL_MIN_ROWS = 5_000
RANDOM_SEED = 42
PSEUDONYM_SALT_ENV = "BAN6800_PSEUDONYM_SALT"
MLFLOW_EXPERIMENT = "module3_pipeline"

EXTREME_MISSINGNESS_THRESHOLD = 0.90
MISSINGNESS_COLUMNS = ("payer_code", "medical_specialty")
DEDUPLICATE_PATIENTS = True
RARE_CATEGORY_MINIMUM_K = 11
KANONYMITY_MINIMUM_K = 5
MIN_GROUP_SHARE = 0.05
MIN_GROUP_COUNT = 500
DISPARATE_IMPACT_THRESHOLD = 0.80

SENSITIVE_COLUMNS = ("race", "gender", "age")
PROTECTED_COLUMNS = ("race", "gender", "age")
AGE_BRACKETS = (
    "[0-10)",
    "[10-20)",
    "[20-30)",
    "[30-40)",
    "[40-50)",
    "[50-60)",
    "[60-70)",
    "[70-80)",
    "[80-90)",
    "[90-100)",
)
DECEASED_DISPOSITION_IDS = (11, 13, 14, 19, 20, 21)
MEDICATION_COLUMNS = (
    "metformin",
    "repaglinide",
    "nateglinide",
    "chlorpropamide",
    "glimepiride",
    "acetohexamide",
    "glipizide",
    "glyburide",
    "tolbutamide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "miglitol",
    "troglipton",
    "troglitazone",
    "tolazamide",
    "examide",
    "citoglipton",
    "insulin",
    "glyburide-metformin",
    "glipizide-metformin",
    "glimepiride-pioglitazone",
    "metformin-rosiglitazone",
    "metformin-pioglitazone",
)
ID_MAPPING_COLUMN_NAMES = (
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
)
