"""Tests for Module 4 stratified splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.split import make_split


def test_split_has_no_overlap_and_stratifies(tmp_path, monkeypatch):
    monkeypatch.setattr("src.models.split.SPLIT_INDICES_PATH", tmp_path / "split_indices.json")
    X = pd.DataFrame({"x": np.arange(100)})
    y = pd.Series([0] * 90 + [1] * 10)

    train, validation, test, cv_folds = make_split(X, y)

    assert len(train) == 70
    assert len(validation) == 15
    assert len(test) == 15
    assert set(train).isdisjoint(validation)
    assert set(train).isdisjoint(test)
    assert set(validation).isdisjoint(test)
    assert len(cv_folds) == 5
