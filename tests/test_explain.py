"""Focused tests for privacy-safe explainability helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.explain._common import aggregate_transformed_features
from src.explain.counterfactuals import (
    actionable_feature_names,
    impute_counterfactual_query,
    select_high_risk_indices,
    summarize_candidate,
)
from src.explain.local_explain import _encoded_for_lime


def test_one_hot_shap_contributions_are_aggregated_to_source_feature():
    values = np.array([[0.2, -0.1, 0.4], [0.1, 0.3, -0.2]])
    names = [
        "numeric__num_medications",
        "categorical__A1Cresult_Norm",
        "categorical__A1Cresult_None",
    ]

    grouped, grouped_names = aggregate_transformed_features(
        values,
        names,
        ["num_medications", "A1Cresult"],
    )

    assert grouped_names == ["num_medications", "A1Cresult"]
    np.testing.assert_allclose(grouped[:, 0], [0.2, 0.1])
    np.testing.assert_allclose(grouped[:, 1], [0.3, 0.1])


def test_lime_category_encoding_is_reversible_for_known_categories():
    frame = pd.DataFrame(
        {"age": ["[40-50)", "[60-70)"], "count": [2, 4]}
    )
    categories = {"age": ["[40-50)", "[60-70)"]}

    encoded = _encoded_for_lime(frame, ["age"], categories)

    np.testing.assert_array_equal(encoded[:, 0], [0.0, 1.0])
    np.testing.assert_array_equal(encoded[:, 1], [2.0, 4.0])


def test_counterfactual_features_are_restricted_and_summary_hides_values():
    actionable = actionable_feature_names(
        ["age", "number_inpatient", "num_medications", "medication_change_count"]
    )
    original = pd.Series({"num_medications": 5, "medication_change_count": 1})
    candidate = pd.Series({"num_medications": 4, "medication_change_count": 1})

    result = summarize_candidate(
        original,
        candidate,
        actionable,
        predicted_probability=0.4,
        threshold=0.58,
    )

    assert actionable == ["num_medications", "medication_change_count"]
    assert result == {
        "feasible": True,
        "actionable_change_count": 1,
        "changed_actionable_features": ["num_medications"],
        "risk_below_threshold": True,
        "what_would_need_to_change": (
            "The model score fell below its threshold after changes to "
            "num_medications; this is a model-based scenario, not a clinical recommendation."
        ),
    }


def test_counterfactual_cases_are_high_risk_and_nearest_threshold():
    selected = select_high_risk_indices(
        np.array([0.91, 0.61, 0.55, 0.75, 0.60]),
        threshold=0.60,
    )

    np.testing.assert_array_equal(selected, [4, 1, 3])


def test_counterfactual_query_imputation_uses_training_only_statistics():
    training = pd.DataFrame(
        {"count": [1, 3, 5], "category": ["A", "A", "B"]}
    )
    query = pd.DataFrame({"count": [np.nan], "category": [None]})

    imputed = impute_counterfactual_query(query, training)

    assert imputed.loc[0, "count"] == 3
    assert imputed.loc[0, "category"] == "A"
