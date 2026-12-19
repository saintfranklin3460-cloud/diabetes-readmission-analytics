"""Load and audit data for Module 4 modeling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import roc_auc_score

from src.governance.audit_logger import audited
from src.models.config_models import (
    FEATURE_SPEC_PATH,
    LEAKAGE_REPORT_PATH,
)

TARGET = "readmit_30d"
ID_COLUMN_MARKERS = ("pseudo_id", "patient_nbr", "encounter_id")
EXCLUDED_FROM_FEATURES = (
    "a1c_tested",
    "glucose_tested",
    "discharge_disposition_id",
    "age_midpoint",
)
MAPPING_COLUMNS = (
    "admission_type_id_mapping",
    "discharge_disposition_id_mapping",
    "admission_source_id_mapping",
)


@audited("MODEL_LOAD", "processed_module3", "model_features")
def load_modeling_data(
    parquet_path: str | Path,
    feature_spec_path: str | Path = FEATURE_SPEC_PATH,
    protected_in_features: bool = False,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load data, remove IDs/constants/leakage columns, and return audit-safe matrices."""
    frame = pd.read_parquet(parquet_path)
    spec = json.loads(Path(feature_spec_path).read_text(encoding="utf-8"))
    if TARGET not in frame:
        raise KeyError(f"Missing target column: {TARGET}")

    dropped: dict[str, str] = {}
    id_columns = [
        column
        for column in frame
        if any(marker in column.lower() for marker in ID_COLUMN_MARKERS)
    ]
    for column in id_columns:
        dropped[column] = "pseudonymized or encounter identifier"
    for column in EXCLUDED_FROM_FEATURES:
        if column in frame:
            if column in ("a1c_tested", "glucose_tested") and frame[column].nunique(dropna=False) <= 1:
                dropped[column] = "constant column"
            else:
                dropped[column] = "post-discharge or duplicate derived field"
    for column in MAPPING_COLUMNS:
        if column in frame:
            dropped[column] = "identifier mapping artifact"
    for column in frame:
        if column.lower().endswith("_description"):
            dropped[column] = "identifier description derived from mapped ID"
        if column in spec.get("numeric", []) or column in spec.get("categorical", []) or column in spec.get("ordinal", []):
            continue

    y = frame[TARGET].astype("int8")
    feature_columns = [
        column
        for column in frame
        if column != TARGET
        and column not in dropped
        and (column in spec.get("numeric", []) or column in spec.get("categorical", []) or column in spec.get("ordinal", []))
    ]
    if not protected_in_features:
        feature_columns = [column for column in feature_columns if column not in ("race", "gender")]

    feature_frame = frame[feature_columns].copy()
    sensitive = frame[["race", "gender", "age"]].copy()

    auc_flags: list[dict[str, Any]] = []
    for column in feature_columns:
        series = feature_frame[column]
        if pd.api.types.is_numeric_dtype(series):
            valid = series.notna()
            if valid.sum() >= 2 and y.loc[valid].nunique() == 2:
                try:
                    auc = roc_auc_score(y.loc[valid], series.loc[valid])
                    auc_flags.append({"column": column, "auc": float(max(auc, 1.0 - auc))})
                except ValueError:
                    pass

    suspicious = [item for item in auc_flags if item["auc"] > 0.90]
    report = {
        "data_shape": [int(frame.shape[0]), int(frame.shape[1])],
        "target": TARGET,
        "target_positive_rate": float(y.mean()),
        "columns_dropped": dropped,
        "features": feature_columns,
        "protected_attributes_available": ["race", "gender", "age"],
        "protected_in_features": protected_in_features,
        "no_id_columns_remain": not any(
            any(marker in column.lower() for marker in ID_COLUMN_MARKERS)
            for column in feature_columns
        ),
        "single_feature_auc_scan": auc_flags,
        "features_auc_above_0_9": suspicious,
    }
    LEAKAGE_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    LEAKAGE_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return feature_frame, y, sensitive
