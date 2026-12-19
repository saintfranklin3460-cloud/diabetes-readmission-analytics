"""Tests for Module 4 leakage and identifier removal."""

from __future__ import annotations

from src.models.data_loader import load_modeling_data


def test_real_data_loader_drops_constants_ids_and_discharge_fields():
    X, y, sensitive = load_modeling_data("data/processed/readmission_clean.parquet")

    assert len(X) == len(y) == 69987
    assert "glucose_tested" not in X
    assert "a1c_tested" not in X
    assert "discharge_disposition_id" not in X
    assert "enc_pseudo_id" not in X
    assert "pat_pseudo_id" not in X
    assert set(sensitive) == {"race", "gender", "age"}
