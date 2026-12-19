"""Tests for Module 4 preprocessing."""

from __future__ import annotations

import pandas as pd

from src.models.preprocessing import build_preprocessor


def test_preprocessor_excludes_race_and_gender_without_protected_features():
    preprocessor = build_preprocessor(
        "data/processed/feature_spec.json",
        [
            "race",
            "gender",
            "age",
            "time_in_hospital",
            "A1Cresult",
        ],
        protected_in_features=False,
    )
    frame = pd.DataFrame(
        {
            "race": ["Caucasian"],
            "gender": ["Female"],
            "age": ["[50-60)"],
            "time_in_hospital": [3],
            "A1Cresult": ["None"],
        }
    )
    preprocessor.fit(frame)
    categorical = preprocessor.named_transformers_.get("categorical")
    ordinal = preprocessor.named_transformers_.get("ordinal")
    assert categorical is not None
    assert ordinal is not None
    assert preprocessor.transformers[1][2] == ["A1Cresult"]
