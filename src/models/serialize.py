"""Joblib serialization and metadata export for Module 4."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from sklearn.pipeline import Pipeline

from src.explain._common import load_explanation_context
from src.governance.audit_logger import audited
from src.models.config_models import (
    DATA_PATH,
    MODEL_DIR,
)


def _git_hash() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()


def _data_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@audited("MODEL_SERIALIZE", "selected_model", "joblib_model_artifact")
def export_model() -> dict[str, object]:
    """Export the fitted selected pipeline and aggregate model metadata."""
    context = load_explanation_context()
    pipeline = context["model"]
    if not isinstance(pipeline, Pipeline):
        raise TypeError("Selected model must be an sklearn Pipeline")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib_path = MODEL_DIR / "readmission_model.joblib"
    joblib.dump(pipeline, joblib_path)

    report = context["report"]
    metadata = {
        "model_name": "readmission_risk_model",
        "model_type": "logistic_regression",
        "training_date_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_hash(),
        "mlflow_run_id": context["run_id"],
        "data_file": str(DATA_PATH),
        "data_sha256": _data_hash(DATA_PATH),
        "feature_list": list(context["features"].columns),
        "threshold": float(context["threshold"]),
        "test_metrics": report["test_metrics"],
        "test_metric_confidence_intervals_95": report[
            "test_metric_confidence_intervals_95"
        ],
        "protected_in_features": False,
        "library_versions": {
            "python": sys.version.split()[0],
            "joblib": joblib.__version__,
            "mlflow": mlflow.__version__,
            "sklearn": __import__("sklearn").__version__,
        },
        "onnx_export": "not created",
        "onnx_reason": (
            "Optional ONNX export is deferred until the API and registry "
            "contract are finalized."
        ),
    }
    metadata_path = MODEL_DIR / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {
        "joblib_path": str(joblib_path),
        "metadata_path": str(metadata_path),
        "threshold": metadata["threshold"],
        "mlflow_run_id": context["run_id"],
    }


def verify_round_trip(test_rows: int = 20) -> bool:
    """Load joblib and confirm predictions match the in-memory selected model."""
    context = load_explanation_context()
    joblib_path = MODEL_DIR / "readmission_model.joblib"
    if not joblib_path.is_file():
        raise FileNotFoundError(joblib_path)
    loaded = joblib.load(joblib_path)
    test_features = context["features"].iloc[
        context["test_indices"][:test_rows]
    ]
    in_memory = context["model"].predict_proba(test_features)
    restored = loaded.predict_proba(test_features)
    if not (in_memory == restored).all():
        raise AssertionError("Serialized pipeline predictions do not match")
    return True


if __name__ == "__main__":
    import logging

    logging.getLogger(__name__).info(
        "Serialized model: %s",
        json.dumps(export_model(), indent=2),
    )
