"""Plain-Python sequential runner for the Module 3 ETL pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import pandas as pd

from src.config import (
    MLFLOW_EXPERIMENT,
    RAW_DATA_DIR,
    REPORTS_DIR,
    RUN_SUMMARY,
)
from src.data.anonymize import anonymize_data
from src.data.clean import clean_data
from src.data.export import export_dataset
from src.data.ingest import ingest_raw_data
from src.data.integrate import integrate_id_mappings
from src.data.transform import transform_data
from src.data.validate import build_data_profile, validate_processed, validate_raw
from src.fairness.bias_detection import detect_bias, warn_on_bias_failure

LOGGER = logging.getLogger(__name__)


def write_run_summary(summary: dict[str, object]) -> Path:
    """Write aggregate pipeline run metrics."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    RUN_SUMMARY.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return RUN_SUMMARY


def log_mlflow_metrics(summary: dict[str, object]) -> None:
    """Log aggregate metrics to MLflow when installed."""
    try:
        import mlflow
    except ImportError:
        return
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run():
        mlflow.log_params(
            {
                "deduplicate_patients": True,
                "salt_configured": bool(
                    os.getenv("BAN6800_PSEUDONYM_SALT")
                ),
            }
        )
        mlflow.log_metrics(
            {
                "rows_in": float(summary["rows_raw"]),
                "rows_out": float(summary["rows_out"]),
                "positive_rate": float(summary["positive_rate"]),
            }
        )


def run_pipeline(profile: bool = False) -> dict[str, object]:
    """Execute the same stages used by the Airflow DAG."""
    os.environ.setdefault("BAN6800_ROLE", "data_engineer")
    diabetic, _mapping = ingest_raw_data()
    raw_validation = validate_raw(RAW_DATA_DIR / "diabetic_data.csv")
    cleaned = clean_data(diabetic)
    transformed = transform_data(cleaned)
    integrated = integrate_id_mappings(transformed)
    anonymized, _anonymization = anonymize_data(integrated)
    bias = detect_bias(anonymized, pre_cleaning=diabetic)
    warn_on_bias_failure(bias)
    processed_validation = validate_processed(
        _write_intermediate_csv(anonymized)
    )
    if profile:
        build_data_profile(
            anonymized,
            "data/reports/profile.html",
            enabled=True,
        )
    export_dataset(anonymized)

    summary = {
        "rows_raw": len(diabetic),
        "rows_out": len(anonymized),
        "positive_rate": float(anonymized["readmit_30d"].mean()),
        "raw_validation": raw_validation["success"],
        "processed_validation": processed_validation["success"],
        "bias_status": bias["status"],
    }
    write_run_summary(summary)
    log_mlflow_metrics(summary)
    return summary


def _write_intermediate_csv(frame: pd.DataFrame) -> Path:
    """Write a temporary validation input for file-based validation."""
    path = REPORTS_DIR / "anonymized_validation.csv"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(
        description="Run the BAN6800 diabetes readmission data pipeline",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Generate optional ydata-profiling HTML report",
    )
    return parser.parse_args()


def main() -> None:
    """Run the pipeline CLI."""
    args = parse_args()
    summary = run_pipeline(profile=args.profile)
    LOGGER.info("Pipeline summary: %s", json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
