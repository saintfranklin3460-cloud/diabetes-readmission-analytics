"""Scoring wrapper for the dashboard What-If and synthetic examples."""

from __future__ import annotations

import bisect
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st


ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def risk_band(probability: float) -> str:
    """Map a model score to its relative risk band."""
    if probability < 0.33:
        return "low"
    if probability < 0.67:
        return "medium"
    return "high"


def percentile(score: float, cut_points: list[float]) -> float:
    """Return the validation percentile for a score."""
    if not cut_points:
        return 50.0
    rank = bisect.bisect_left(cut_points, score)
    return round(rank / len(cut_points) * 100, 1)


@st.cache_resource
def load_model_service() -> Any:
    """Load the existing Module 4 model service once."""
    from src.api.model_service import ReadmissionModelService

    return ReadmissionModelService(PROJECT_ROOT / "models" / "readmission_model.joblib")


@st.cache_data
def feature_defaults() -> dict[str, dict[str, Any]]:
    """Load model feature defaults and allowed values."""
    path = ASSETS_DIR / "feature_defaults.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def score_cut_points() -> list[float]:
    """Load validation score percentile cut points."""
    path = ASSETS_DIR / "score_distribution.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [float(value) for value in data.get("percentile_cut_points", [])]


def sanitize_profile(profile: dict[str, Any]) -> dict[str, Any]:
    """Fill missing values and replace unknown categories with safe defaults."""
    defaults = feature_defaults()
    result: dict[str, Any] = {}
    for feature, spec in defaults.items():
        value = profile.get(feature)
        if value is None:
            value = spec.get("default")
        if feature == "age":
            allowed = [f"[{start}-{start + 10})" for start in range(0, 100, 10)]
            if value not in allowed:
                value = "[50-60)"
        if spec["type"] == "categorical":
            allowed = spec.get("allowed") or []
            if allowed and value not in allowed:
                value = spec.get("default")
                if value not in allowed:
                    value = allowed[0]
        elif spec["type"] == "numeric":
            try:
                value = float(value)
            except (TypeError, ValueError):
                value = float(spec.get("default") or 0)
            minimum = spec.get("min")
            maximum = spec.get("max")
            if minimum is not None:
                value = max(float(minimum), value)
            if maximum is not None:
                value = min(float(maximum), value)
        if isinstance(value, float) and np.isnan(value):
            value = 0
        result[feature] = value

    for feature in profile:
        if feature not in result:
            result[feature] = profile[feature]
    return result


def score_profile(profile: dict[str, Any]) -> dict[str, Any]:
    """Score one synthetic profile and calculate grouped local contributions."""
    clean = sanitize_profile(profile)
    frame = pd.DataFrame([clean])
    service = load_model_service()
    probability = float(service.model.predict_proba(frame[service.feature_names])[:, 1][0])
    cut_points = score_cut_points()

    contributions: dict[str, float] = {}
    pipeline = getattr(service.model, "named_steps", None)
    if pipeline and "preprocessor" in pipeline and "classifier" in pipeline:
        preprocessor = pipeline["preprocessor"]
        classifier = pipeline["classifier"]
        transformed = preprocessor.transform(frame[service.feature_names])
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        coefficients = np.asarray(classifier.coef_[0], dtype=float)
        names = list(preprocessor.get_feature_names_out())
        for index, transformed_name in enumerate(names):
            suffix = str(transformed_name).split("__", maxsplit=1)[-1]
            matches = [
                name
                for name in service.feature_names
                if suffix == name or suffix.startswith(f"{name}_")
            ]
            original = max(matches, key=len) if matches else suffix
            contribution = float(transformed[0, index] * coefficients[index])
            contributions[original] = contributions.get(original, 0.0) + contribution

    top_drivers = [
        {"feature": name, "contribution": value}
        for name, value in sorted(
            contributions.items(),
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:8]
    ]
    score = round(probability, 6)
    return {
        "risk_score": score,
        "band": risk_band(score),
        "percentile": percentile(score, cut_points),
        "top_drivers": top_drivers,
    }
