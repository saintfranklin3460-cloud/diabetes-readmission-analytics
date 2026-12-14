"""Cleaning utilities for UCI diabetes encounter data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CLEANING_REPORT,
    DECEASED_DISPOSITION_IDS,
    DEDUPLICATE_PATIENTS,
    EXTREME_MISSINGNESS_THRESHOLD,
    MISSINGNESS_COLUMNS,
    MISSINGNESS_REPORT,
)
from src.governance.audit_logger import audited


def replace_missing_markers(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace '?' values with pandas missing values."""
    return frame.replace("?", np.nan)


def report_missingness(
    frame: pd.DataFrame,
    output_path: str | Path = MISSINGNESS_REPORT,
) -> pd.DataFrame:
    """Write per-column missingness aggregates."""
    report = pd.DataFrame(
        {
            "missing_count": frame.isna().sum(),
            "missing_rate": frame.isna().mean(),
        }
    )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(path)
    return report


def drop_extreme_missing_columns(
    frame: pd.DataFrame,
    threshold: float = EXTREME_MISSINGNESS_THRESHOLD,
) -> tuple[pd.DataFrame, list[str]]:
    """Drop columns whose missingness exceeds a configurable threshold."""
    missing_rates = frame.isna().mean()
    dropped = [
        str(column)
        for column, missing_rate in missing_rates.items()
        if float(missing_rate) > threshold
    ]
    return frame.drop(columns=dropped), dropped


def add_missing_categories(
    frame: pd.DataFrame,
    columns: tuple[str, ...] = MISSINGNESS_COLUMNS,
) -> pd.DataFrame:
    """Add Unknown categories and missing indicators for selected columns."""
    cleaned = frame.copy()
    for column in columns:
        if column in cleaned.columns:
            cleaned[f"{column}_missing"] = cleaned[column].isna().astype("int8")
            cleaned[column] = cleaned[column].fillna("Unknown")
    return cleaned


def clean_race(frame: pd.DataFrame) -> pd.DataFrame:
    """Coarse unknown race values to the explicit Unknown category."""
    cleaned = frame.copy()
    if "race" in cleaned:
        cleaned["race"] = cleaned["race"].fillna("Unknown")
        cleaned.loc[cleaned["race"].eq("?"), "race"] = "Unknown"
    return cleaned


def remove_invalid_gender(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove the small Unknown/Invalid gender cohort."""
    if "gender" not in frame:
        return frame.copy(), 0
    removed = int(frame["gender"].eq("Unknown/Invalid").sum())
    return frame.loc[frame["gender"].ne("Unknown/Invalid")].copy(), removed


def remove_ineligible_discharges(
    frame: pd.DataFrame,
    disposition_ids: tuple[int, ...] = DECEASED_DISPOSITION_IDS,
) -> tuple[pd.DataFrame, int]:
    """Remove encounters ending in death or hospice dispositions."""
    if "discharge_disposition_id" not in frame:
        return frame.copy(), 0
    numeric_ids = pd.to_numeric(
        frame["discharge_disposition_id"],
        errors="coerce",
    )
    mask = numeric_ids.isin(disposition_ids)
    removed = int(mask.sum())
    return frame.loc[~mask].copy(), removed


def deduplicate_encounters(
    frame: pd.DataFrame,
    enabled: bool = DEDUPLICATE_PATIENTS,
) -> tuple[pd.DataFrame, int]:
    """Drop exact duplicates and keep the first encounter by encounter ID."""
    cleaned = frame.copy()
    before = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    if enabled and "encounter_id" in cleaned and "patient_nbr" in cleaned:
        cleaned["_encounter_sort"] = pd.to_numeric(
            cleaned["encounter_id"],
            errors="coerce",
        )
        cleaned = (
            cleaned.sort_values("_encounter_sort", na_position="last")
            .drop_duplicates(subset=["patient_nbr"], keep="first")
            .drop(columns="_encounter_sort")
        )
    return cleaned, before - len(cleaned)


def drop_zero_variance_columns(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Drop zero-variance columns."""
    dropped = [
        str(column)
        for column in frame.columns
        if frame[column].nunique(dropna=False) <= 1
    ]
    return frame.drop(columns=dropped), dropped


def _append_cleaning_record(
    report_path: Path,
    record: dict[str, Any],
) -> None:
    """Append one cleaning step record to the JSON report."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report: list[dict[str, Any]] = []
    if report_path.is_file():
        loaded = json.loads(report_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            report = loaded
    report.append(record)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


@audited("TRANSFORM", "diabetic_data_raw", CLEANING_REPORT)
def clean_data(
    frame: pd.DataFrame,
    output_path: str | Path = CLEANING_REPORT,
) -> pd.DataFrame:
    """Run the deterministic cleaning pipeline and write an aggregate report."""
    report_path = Path(output_path)
    if report_path.is_file():
        report_path.unlink()

    cleaned = replace_missing_markers(frame)
    _append_cleaning_record(
        report_path,
        {"step": "replace_missing_markers", "rows": len(cleaned)},
    )
    report_missingness(cleaned)

    cleaned, dropped = drop_extreme_missing_columns(cleaned)
    _append_cleaning_record(
        report_path,
        {"step": "drop_extreme_missing_columns", "columns_removed": dropped},
    )
    cleaned = add_missing_categories(cleaned)
    cleaned = clean_race(cleaned)
    cleaned, invalid_count = remove_invalid_gender(cleaned)
    _append_cleaning_record(
        report_path,
        {"step": "remove_invalid_gender", "rows_removed": invalid_count},
    )
    cleaned, deceased_count = remove_ineligible_discharges(cleaned)
    _append_cleaning_record(
        report_path,
        {"step": "remove_ineligible_discharges", "rows_removed": deceased_count},
    )
    cleaned, duplicate_count = deduplicate_encounters(cleaned)
    _append_cleaning_record(
        report_path,
        {"step": "deduplicate_encounters", "rows_removed": duplicate_count},
    )
    cleaned, zero_variance = drop_zero_variance_columns(cleaned)
    _append_cleaning_record(
        report_path,
        {"step": "drop_zero_variance_columns", "columns_removed": zero_variance},
    )
    _append_cleaning_record(
        report_path,
        {"step": "complete", "rows_out": len(cleaned), "columns_out": len(cleaned.columns)},
    )
    return cleaned
