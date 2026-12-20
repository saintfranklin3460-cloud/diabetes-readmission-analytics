"""Load and validate the exported Module 4 model once."""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from src.governance.audit_logger import utc_now, write_audit_entry
from src.models.config_models import MODEL_DIR


def risk_band(probability: float) -> str:
    """Map probability to low, medium, or high; threshold does not change bands."""
    if probability < 0.33:
        return "low"
    if probability < 0.67:
        return "medium"
    return "high"


class ReadmissionModelService:
    """Privacy-safe model service loaded once per API process."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        configured = model_path or os.getenv(
            "READMISSION_MODEL_PATH",
            MODEL_DIR / "readmission_model.joblib",
        )
        self.model_path = Path(configured)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model artifact not found: {self.model_path}")
        self.model = joblib.load(self.model_path)

        metadata_path = MODEL_DIR / "model_metadata.json"
        override_metadata = os.getenv("READMISSION_MODEL_METADATA")
        if override_metadata:
            metadata_path = Path(override_metadata)
        if metadata_path.is_file():
            self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        else:
            self.metadata = {}
        self.threshold = float(
            os.getenv(
                "READMISSION_MODEL_THRESHOLD",
                self.metadata.get("threshold", 0.5),
            )
        )
        self.model_version = str(
            self.metadata.get("model_registry_version")
            or self.metadata.get("mlflow_run_id")
            or "unknown"
        )
        self.feature_names = list(self.metadata.get("feature_list") or [])
        if not self.feature_names:
            if hasattr(self.model, "feature_names_in_"):
                self.feature_names = list(self.model.feature_names_in_)
            else:
                self.feature_names = list(
                    getattr(
                        self.model.named_steps["preprocessor"],
                        "feature_names_in_",
                        [],
                    )
                )

    def predict(
        self,
        frame: pd.DataFrame,
    ) -> tuple[np.ndarray, list[list[str]]]:
        """Return probabilities and aggregate-safe top-feature explanations."""
        missing = [name for name in self.feature_names if name not in frame]
        unknown = [name for name in frame if name not in self.feature_names]
        if missing:
            raise ValueError("Missing model features")
        if unknown:
            raise ValueError("Unknown model features")
        probabilities = self.model.predict_proba(frame[self.feature_names])[:, 1]

        pipeline = getattr(self.model, "named_steps", None)
        if pipeline is not None and "preprocessor" in pipeline:
            preprocessor = pipeline["preprocessor"]
            classifier = pipeline["classifier"]
            transformed = preprocessor.transform(frame[self.feature_names])
            if hasattr(transformed, "toarray"):
                transformed = transformed.toarray()
            transformed_names = list(preprocessor.get_feature_names_out())
            try:
                explainer = shap.LinearExplainer(
                    classifier,
                    np.zeros((1, transformed.shape[1])),
                )
                raw_values = np.asarray(
                    explainer.shap_values(np.asarray(transformed, dtype=float)),
                    dtype=float,
                )
                if raw_values.ndim == 1:
                    raw_values = raw_values.reshape(1, -1)
                grouped: dict[str, float] = {}
                for index, transformed_name in enumerate(transformed_names):
                    suffix = transformed_name.split("__", maxsplit=1)[-1]
                    matches = [
                        name
                        for name in self.feature_names
                        if suffix == name or suffix.startswith(f"{name}_")
                    ]
                    original = max(matches, key=len) if matches else suffix
                    grouped.setdefault(original, 0.0)
                    grouped[original] += float(
                        np.abs(raw_values[:, index]).mean()
                    )
                top_names = sorted(
                    grouped,
                    key=lambda name: grouped[name],
                    reverse=True,
                )[:5]
            except (TypeError, ValueError, ImportError):
                top_names = self.feature_names[:5]
        else:
            top_names = self.feature_names[:5]

        explanations = [
            [f"{name}: notable model association" for name in top_names]
            for _ in range(len(frame))
        ]
        return probabilities, explanations

    def audit_prediction(
        self,
        *,
        status: str,
        band: str | None = None,
    ) -> None:
        """Write only timestamp, version, status, and risk band."""
        write_audit_entry(
            {
                "timestamp_utc": utc_now(),
                "action": "API_PREDICT",
                "model_version": self.model_version,
                "status": status,
                "risk_band": band,
            }
        )
