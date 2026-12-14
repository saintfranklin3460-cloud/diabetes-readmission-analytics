"""Data validation for raw and processed datasets."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from src.config import (
    AGE_BRACKETS,
    MODEL_MIN_ROWS,
    RAW_ROW_MAX,
    RAW_ROW_MIN,
)
from src.governance.audit_logger import audited

LOGGER = logging.getLogger(__name__)
ALLOWED_DIAG_GROUPS = {
    "circulatory",
    "respiratory",
    "digestive",
    "diabetes",
    "injury",
    "musculoskeletal",
    "genitourinary",
    "neoplasms",
    "other",
}


def _failed(
    suite_name: str,
    checks: Iterable[tuple[str, bool, str]],
) -> dict[str, object]:
    """Build a validation result with explicit critical and warning states."""
    results = [
        {
            "expectation": name,
            "success": bool(success),
            "critical": True,
            "details": details,
        }
        for name, success, details in checks
    ]
    failed = [result["expectation"] for result in results if not result["success"]]
    return {
        "suite": suite_name,
        "success": not failed,
        "critical_failures": failed,
        "warnings": [],
        "results": results,
    }


def validate_raw_frame(frame: pd.DataFrame) -> dict[str, object]:
    """Validate the raw UCI encounter table."""
    checks: list[tuple[str, bool, str]] = []
    checks.append(("expected_columns_present", "encounter_id" in frame and "patient_nbr" in frame and "readmitted" in frame, "required raw columns"))
    checks.append(("row_count_range", RAW_ROW_MIN <= len(frame) <= RAW_ROW_MAX, f"row_count={len(frame)}"))
    if "encounter_id" in frame:
        checks.append(("encounter_id_unique", frame["encounter_id"].is_unique, "encounter_id must be unique"))
        checks.append(("encounter_id_not_null", frame["encounter_id"].notna().all(), "encounter_id must not contain nulls"))
    if "patient_nbr" in frame:
        checks.append(("patient_nbr_not_null", frame["patient_nbr"].notna().all(), "patient_nbr must not contain nulls"))
    if "readmitted" in frame:
        unexpected = set(frame["readmitted"].dropna()) - {"<30", ">30", "NO"}
        checks.append(("readmitted_value_set", not unexpected, f"unexpected={sorted(unexpected)}"))
    if "age" in frame:
        unexpected = set(frame["age"].dropna()) - set(AGE_BRACKETS)
        checks.append(("age_value_set", not unexpected, f"unexpected={sorted(unexpected)}"))
    if "gender" in frame:
        unexpected = set(frame["gender"].dropna()) - {"Male", "Female", "Unknown/Invalid"}
        checks.append(("gender_value_set", not unexpected, f"unexpected={sorted(unexpected)}"))

    result = _failed("raw_data_suite", checks)
    if "readmitted" in frame:
        positive_rate = float(frame["readmitted"].eq("<30").mean())
        if not 0.05 <= positive_rate <= 0.20:
            result["warnings"].append((
                "raw_positive_rate",
                positive_rate,
            ))
    return result


def validate_processed_frame(frame: pd.DataFrame) -> dict[str, object]:
    """Validate the model-ready processed dataset."""
    checks: list[tuple[str, bool, str]] = []
    checks.append(("row_count_minimum", len(frame) > MODEL_MIN_ROWS, f"row_count={len(frame)}"))
    if "readmit_30d" in frame:
        invalid_target = set(frame["readmit_30d"].dropna()) - {0, 1}
        checks.append(("target_value_set", not invalid_target, f"invalid={sorted(invalid_target)}"))
        checks.append(("target_not_null", frame["readmit_30d"].notna().all(), "readmit_30d must not contain nulls"))
        positive_rate = float(frame["readmit_30d"].mean())
        if not 0.05 <= positive_rate <= 0.20:
            checks.append(("target_positive_rate_warning", True, f"positive_rate={positive_rate:.4f}"))
    checks.append(("pseudonym_encounter_unique", "enc_pseudo_id" not in frame or frame["enc_pseudo_id"].is_unique, "enc_pseudo_id must be unique"))
    checks.append(("pseudonym_patient_unique", "pat_pseudo_id" not in frame or frame["pat_pseudo_id"].is_unique, "pat_pseudo_id must be unique"))
    checks.append(("original_ids_removed", "encounter_id" not in frame and "patient_nbr" not in frame, "direct identifiers must be absent"))

    if "time_in_hospital" in frame:
        numeric = pd.to_numeric(frame["time_in_hospital"], errors="coerce")
        checks.append(("time_in_hospital_range", numeric.between(1, 14).all(), "range must be 1-14"))
    if "num_medications" in frame:
        numeric = pd.to_numeric(frame["num_medications"], errors="coerce")
        checks.append(("num_medications_nonnegative", numeric.ge(0).all(), "num_medications must be >= 0"))
    if "number_inpatient" in frame:
        numeric = pd.to_numeric(frame["number_inpatient"], errors="coerce")
        checks.append(("number_inpatient_nonnegative", numeric.ge(0).all(), "number_inpatient must be >= 0"))

    for column in ("diag_1_group", "diag_2_group", "diag_3_group"):
        if column in frame:
            unexpected = set(frame[column].dropna()) - ALLOWED_DIAG_GROUPS
            checks.append((f"{column}_value_set", not unexpected, f"unexpected={sorted(unexpected)}"))

    return _failed("processed_data_suite", checks)


def write_validation_report(
    result: dict[str, object],
    output_path: str | Path,
) -> None:
    """Write aggregate validation metadata."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")


@audited("VALIDATE", "dataset_path", "data/reports/validation_report.json")
def validate_raw(
    data_path: str | Path,
) -> dict[str, object]:
    """Validate a raw CSV and return a result."""
    frame = pd.read_csv(data_path)
    result = validate_raw_frame(frame)
    write_validation_report(result, "data/reports/raw_validation.json")
    if not result["success"]:
        raise RuntimeError(
            f"Critical raw validation failures: {result['critical_failures']}"
        )
    return result


@audited("VALIDATE", "dataset_path", "data/reports/validation_report.json")
def validate_processed(
    data_path: str | Path,
) -> dict[str, object]:
    """Validate a processed CSV or parquet file and return a result."""
    path = Path(data_path)
    if path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(path)
    else:
        frame = pd.read_csv(path)
    result = validate_processed_frame(frame)
    write_validation_report(result, "data/reports/processed_validation.json")
    if not result["success"]:
        raise RuntimeError(
            f"Critical processed validation failures: "
            f"{result['critical_failures']}"
        )
    return result


def build_data_profile(
    frame: pd.DataFrame,
    output_path: str | Path,
    enabled: bool = False,
) -> bool:
    """Generate an optional ydata-profiling report."""
    if not enabled:
        return False
    try:
        from ydata_profiling import ProfileReport
    except ImportError:
        LOGGER.warning("ydata-profiling is unavailable; profile report skipped")
        return False
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ProfileReport(frame, minimal=True).to_file(path)
    return True


def validate_with_great_expectations(
    frame: pd.DataFrame,
    suite_name: str,
    ge_root: str | Path,
) -> dict[str, object]:
    """Run a file-context GE validation when GE is installed."""
    try:
        import great_expectations as gx
    except ImportError:
        LOGGER.warning(
            "Great Expectations is unavailable; using pandas validation fallback"
        )
        if suite_name == "raw_data_suite":
            return validate_raw_frame(frame)
        return validate_processed_frame(frame)

    context = gx.get_context(context_root_dir=str(ge_root))
    suite = context.suites.get(suite_name)
    datasource_name = f"{suite_name}_pandas"
    try:
        datasource = context.data_sources.get(datasource_name)
    except KeyError:
        datasource = context.data_sources.add_pandas(datasource_name)
    asset_name = "in_memory_dataframe"
    try:
        asset = datasource.get_asset(asset_name)
    except KeyError:
        asset = datasource.add_dataframe_asset(asset_name)
    batch_request = asset.build_batch_request(dataframe=frame)
    batch_definition = asset.get_batch_definition("default")
    validation = batch_definition.validate(
        suite,
        batch_request=batch_request,
    )
    success = bool(validation.success)
    failures = []
    for result in getattr(validation, "results", []):
        if not getattr(result, "success", False):
            failures.append(str(getattr(result, "expectation_config", "unknown")))
    result = {
        "suite": suite_name,
        "success": success,
        "critical_failures": failures,
        "warnings": [],
        "results": [],
    }
    if not success:
        LOGGER.error("Great Expectations suite %s failed", suite_name)
    return result
