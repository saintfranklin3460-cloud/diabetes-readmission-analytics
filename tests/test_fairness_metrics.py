"""Focused tests for Module 4 Fairlearn subgroup metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.fairness.fairness_metrics import evaluate_group_fairness
from src.fairness.mitigation import _eligible_intersections


def test_fairlearn_group_metrics_and_bootstrap_match_known_values():
    truth = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    predictions = np.array([0, 1, 1, 1, 0, 0, 1, 0])
    groups = pd.Series(["A"] * 4 + ["B"] * 4)

    result = evaluate_group_fairness(
        truth,
        predictions,
        groups,
        attribute="race",
        min_group_count=5,
        n_bootstrap=100,
        seed=7,
    )

    assert result["summary"]["demographic_parity_difference"] == pytest.approx(0.5)
    assert result["summary"]["demographic_parity_ratio"] == pytest.approx(1 / 3)
    assert result["summary"]["equalized_odds_difference"] == pytest.approx(0.5)
    assert result["summary"]["equal_opportunity_difference"] == pytest.approx(0.5)
    assert result["summary"]["disparate_impact_flag"] is True
    assert all(row["confidence"] == "low confidence" for row in result["group_metrics"])
    assert result["summary"]["confidence_intervals_95"][
        "equalized_odds_difference"
    ]["valid_replicates"] == 100


def test_fairness_metrics_reject_misaligned_inputs():
    with pytest.raises(ValueError, match="matching"):
        evaluate_group_fairness(
            [0, 1],
            [0],
            pd.Series(["A", "B"]),
            attribute="race",
            n_bootstrap=10,
        )


def test_race_gender_intersection_filters_cells_below_minimum_count():
    race = pd.Series(["A", "A", "A", "A", "B"])
    gender = pd.Series(["F", "F", "F", "M", "F"])

    groups, excluded = _eligible_intersections(race, gender, minimum_count=3)

    assert groups.dropna().unique().tolist() == ["A / F"]
    assert {cell["group"] for cell in excluded} == {"A / M", "B / F"}
