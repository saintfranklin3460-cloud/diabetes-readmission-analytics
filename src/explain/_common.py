"""Shared data and model loading for Module 4 explanations."""

from __future__ import annotations

import json
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from src.governance.audit_logger import audited
from src.models.config_models import (
    DATA_PATH,
    FEATURE_SPEC_PATH,
    METRICS_DIR,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
)
from src.models.data_loader import load_modeling_data
from src.models.split import make_split


@audited("EXPLAIN_LOAD", "processed_module3", "selected_model_features")
def load_explanation_context() -> dict[str, Any]:
    """Load selected fitted model and the fixed train/validation/test partitions."""
    report_path = METRICS_DIR / "final_evaluation.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Stage 3 evaluation report not found: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "completed":
        raise RuntimeError("Stage 3 evaluation report is not complete")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    experiment = mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT)
    if experiment is None:
        raise RuntimeError(f"MLflow experiment not found: {MLFLOW_EXPERIMENT}")
    run_id = report["selected_model"]["run_id"]
    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
    matching = runs.loc[runs["run_id"] == run_id]
    if matching.empty or matching.iloc[0]["status"] != "FINISHED":
        raise RuntimeError(f"Selected MLflow run is unavailable: {run_id}")
    model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")

    features, labels, _ = load_modeling_data(
        DATA_PATH,
        FEATURE_SPEC_PATH,
        protected_in_features=False,
    )
    train_indices, validation_indices, test_indices, _ = make_split(features, labels)
    return {
        "model": model,
        "features": features,
        "labels": labels,
        "train_indices": train_indices,
        "validation_indices": validation_indices,
        "test_indices": test_indices,
        "threshold": float(report["threshold_selection"]["threshold"]),
        "run_id": run_id,
        "report": report,
    }


def dense_array(matrix: Any) -> np.ndarray:
    """Convert sparse or dense transformed features to a float matrix."""
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=float)


def aggregate_transformed_features(
    shap_values: np.ndarray,
    transformed_names: list[str],
    input_features: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Sum one-hot SHAP contributions back to their original input feature."""
    if shap_values.ndim != 2 or shap_values.shape[1] != len(transformed_names):
        raise ValueError("SHAP values must align with transformed feature names")
    feature_map: dict[str, list[int]] = {name: [] for name in input_features}
    for index, transformed_name in enumerate(transformed_names):
        suffix = transformed_name.split("__", maxsplit=1)[-1]
        matches = [
            feature
            for feature in input_features
            if suffix == feature or suffix.startswith(f"{feature}_")
        ]
        original_name = max(matches, key=len) if matches else suffix
        feature_map.setdefault(original_name, []).append(index)
    grouped_names = [name for name, indices in feature_map.items() if indices]
    grouped_values = np.column_stack(
        [shap_values[:, feature_map[name]].sum(axis=1) for name in grouped_names]
    )
    return grouped_values, grouped_names


def numeric_display_values(frame: pd.DataFrame) -> pd.DataFrame:
    """Create numeric-only values for aggregate SHAP plotting."""
    display = pd.DataFrame(index=frame.index)
    for column in frame.columns:
        if pd.api.types.is_numeric_dtype(frame[column]):
            display[column] = pd.to_numeric(frame[column], errors="coerce")
        else:
            display[column] = pd.Categorical(frame[column]).codes.astype(float)
    return display.fillna(-1.0)
