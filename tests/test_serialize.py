"""Tests for Stage 6 model serialization."""

from __future__ import annotations

from pathlib import Path

import joblib

from src.models.serialize import verify_round_trip


def test_serialized_pipeline_round_trip():
    model_path = Path("models/readmission_model.joblib")
    if not model_path.is_file():
        import src.models.serialize as serialize

        serialize.export_model()
    assert model_path.is_file()
    assert verify_round_trip(test_rows=20)
    loaded = joblib.load(model_path)
    assert hasattr(loaded, "predict_proba")
