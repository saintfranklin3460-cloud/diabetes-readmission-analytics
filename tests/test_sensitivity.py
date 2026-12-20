"""Synthetic tests for Stage 6 sensitivity and monitoring helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.monitoring import ks_statistic, monitoring_report, psi
from src.models.sensitivity import (
    missingify,
    perturb_numeric,
    swap_rare_categories,
)


def test_numeric_and_missing_perturbations_are_reproducible():
    frame = pd.DataFrame(
        {
            "count": [1.0, 2.0, 3.0, 4.0],
            "category": ["A", "A", "B", "C"],
        }
    )

    first = perturb_numeric(frame, 0.10, seed=42)
    second = perturb_numeric(frame, 0.10, seed=42)
    masked = missingify(frame, 0.25, seed=42)

    pd.testing.assert_frame_equal(first, second)
    assert masked.isna().sum().sum() > 0
    assert not first["category"].isna().any()


def test_rare_categories_are_replaced_and_parameters_are_validated():
    frame = pd.DataFrame({"category": ["A"] * 20 + ["B"] * 2 + ["C"] * 3})

    changed = swap_rare_categories(frame, minimum_count=5)

    assert set(changed["category"]) == {"A", "Other"}
    with pytest.raises(ValueError, match="minimum_count"):
        swap_rare_categories(frame, minimum_count=0)


def test_psi_detects_shift_and_ks_is_bounded():
    reference = pd.Series([1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
    shifted = pd.Series([10.0, 10.0, 11.0, 11.0, 12.0, 12.0])

    stable_psi = psi(reference, reference.copy())
    shifted_psi = psi(reference, shifted)
    statistic = ks_statistic(reference, shifted)

    assert stable_psi == pytest.approx(0.0)
    assert shifted_psi > stable_psi
    assert 0 <= statistic <= 1


def test_monitoring_report_handles_numeric_and_categorical_columns():
    reference = pd.DataFrame(
        {"numeric": [1, 2, 3, 4], "category": ["A", "A", "B", "C"]}
    )
    current = pd.DataFrame(
        {"numeric": [1, 2, 4, 5], "category": ["A", "B", "B", "C"]}
    )

    report = monitoring_report(reference, current)

    assert set(report["feature"]) == {"numeric", "category"}
    numeric_row = report.loc[report["feature"] == "numeric"].iloc[0]
    categorical_row = report.loc[report["feature"] == "category"].iloc[0]
    assert numeric_row["ks"] is not None
    assert np.isnan(categorical_row["ks"])
