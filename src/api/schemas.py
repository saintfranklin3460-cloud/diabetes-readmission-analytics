"""Pydantic request and response schemas for the readmission API."""

from __future__ import annotations

import json
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, create_model

from src.models.config_models import DATA_PATH, FEATURE_SPEC_PATH, MODEL_DIR


class PredictionResponse(BaseModel):
    """One aggregate, privacy-safe prediction response."""

    model_config = ConfigDict(extra="forbid")

    risk_probability: float = Field(ge=0, le=1)
    risk_band: Literal["low", "medium", "high"]
    predicted_label: Literal[0, 1]
    top_drivers: list[str]
    model_version: str
    disclaimer: str = "decision support only, human review required"


def _categorical_values(column: str) -> tuple[str, ...]:
    """Read observed categorical values locally; no values are logged or exported."""
    frame = pd.read_parquet(DATA_PATH, columns=[column])
    values = sorted(str(value) for value in frame[column].dropna().unique())
    if not values:
        return ("Unknown",)
    return tuple(values)


spec = json.loads(FEATURE_SPEC_PATH.read_text(encoding="utf-8"))
metadata_path = MODEL_DIR / "model_metadata.json"
metadata = (
    json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata_path.is_file()
    else {}
)
feature_names = list(metadata.get("feature_list") or spec["numeric"] + spec["categorical"] + spec["ordinal"])

feature_fields: dict[str, tuple[object, object]] = {}
for column in feature_names:
    if column in spec["numeric"]:
        feature_fields[column] = (
            float,
            Field(default=0.0, ge=0.0, le=1_000_000.0),
        )
    elif column in spec["ordinal"]:
        age_values = tuple(f"[{start}-{start + 10})" for start in range(0, 100, 10))
        age_literal = Literal.__getitem__(age_values)
        feature_fields[column] = (age_literal, Field(...))
    else:
        values = _categorical_values(column)
        categorical_literal = Literal.__getitem__(values)
        feature_fields[column] = (categorical_literal, Field(...))


PredictionRequest = create_model(
    "PredictionRequest",
    __config__=ConfigDict(extra="forbid", populate_by_name=True),
    **feature_fields,
)


class BatchPredictionRequest(BaseModel):
    """Batch payload with a bounded aggregate-only record count."""

    model_config = ConfigDict(extra="forbid")

    records: list[PredictionRequest] = Field(min_length=1, max_length=100)


class BatchPredictionResponse(BaseModel):
    """Aggregate batch results."""

    model_config = ConfigDict(extra="forbid")

    predictions: list[PredictionResponse]
