"""Tests for target creation and transformation helpers."""

from __future__ import annotations

from src.data.transform import (
    add_age_features,
    create_target,
    engineer_features,
    group_icd9,
)


def test_target_creation_is_binary_and_drops_readmitted(synthetic_encounters):
    transformed = create_target(synthetic_encounters)
    assert "readmitted" not in transformed
    assert set(transformed["readmit_30d"].unique()).issubset({0, 1})
    for source, target in zip(
        synthetic_encounters["readmitted"],
        transformed["readmit_30d"],
    ):
        assert target == (1 if source == "<30" else 0)


def test_icd9_group_edge_cases():
    assert group_icd9("250.01") == "diabetes"
    assert group_icd9("410") == "circulatory"
    assert group_icd9("V10") == "other"
    assert group_icd9("E812") == "other"
    assert group_icd9("999") == "other"


def test_feature_engineering_arithmetic(synthetic_encounters):
    frame = synthetic_encounters.copy()
    frame["change"] = [
        "Ch" if index % 2 == 0 else "No"
        for index in range(len(frame))
    ]
    result = engineer_features(frame)
    assert result["medication_change_count"].sum() == 300
    assert "total_prior_visits" in result
    assert "active_diabetes_medication_count" in result
    assert "a1c_tested" in result
    assert "glucose_tested" in result


def test_age_midpoint_and_bracket_are_preserved(synthetic_encounters):
    result = add_age_features(synthetic_encounters)
    assert "age" in result
    assert "age_midpoint" in result
    assert set(result["age_midpoint"].dropna()).issubset(
        {5.0, 15.0, 25.0, 35.0, 45.0, 55.0, 65.0, 75.0, 85.0, 95.0}
    )
