"""Tests for validation threshold selection and metric reporting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.evaluate import (
    bootstrap_confidence_intervals,
    calculate_metrics,
    select_threshold,
)


def test_threshold_selection_obeys_precision_and_reports_recall_workload():
    y_true = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])
    probabilities = np.array([0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.7, 0.9])

    selected = select_threshold(y_true, probabilities, min_precision=0.5)

    assert selected["precision_constraint_met"] is True
    assert selected["precision"] >= 0.5
    assert selected["recall_target_threshold"]["recall"] >= 0.7
    assert 0 < selected["recall_target_threshold"]["flagged_per_100"] <= 100


def test_threshold_selection_reports_fallback_when_precision_is_infeasible():
    y_true = pd.Series([0] * 9 + [1])
    probabilities = np.full(10, 0.2)

    selected = select_threshold(y_true, probabilities, min_precision=0.15)

    assert selected["precision_constraint_met"] is False
    assert selected["fallback_used"] is True
    assert selected["precision"] == pytest.approx(0.1)


def test_metrics_at_threshold_and_bootstrap_are_reproducible():
    y_true = np.array([0, 0, 1, 1, 0, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.7, 0.3, 0.6])

    metrics = calculate_metrics(y_true, probabilities, threshold=0.5)
    first = bootstrap_confidence_intervals(
        y_true,
        probabilities,
        threshold=0.5,
        n_bootstrap=50,
        seed=17,
    )
    second = bootstrap_confidence_intervals(
        y_true,
        probabilities,
        threshold=0.5,
        n_bootstrap=50,
        seed=17,
    )

    assert metrics["roc_auc"] == 1.0
    assert metrics["recall"] == 1.0
    assert first == second
    assert first["roc_auc"]["valid_replicates"] <= 50
    assert first["roc_auc"]["lower"] <= first["roc_auc"]["upper"]


def test_metrics_reject_mismatched_or_invalid_probabilities():
    with pytest.raises(ValueError, match="matching"):
        calculate_metrics([0, 1], np.array([0.2]), threshold=0.5)
    with pytest.raises(ValueError, match="between zero and one"):
        calculate_metrics([0, 1], np.array([0.2, 1.1]), threshold=0.5)
