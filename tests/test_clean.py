"""Tests for cleaning utilities."""

from __future__ import annotations

import pandas as pd

from src.data.clean import (
    add_missing_categories,
    deduplicate_encounters,
    remove_ineligible_discharges,
    remove_invalid_gender,
    replace_missing_markers,
)


def test_replace_missing_markers(synthetic_encounters):
    cleaned = replace_missing_markers(synthetic_encounters)
    assert cleaned["race"].isna().sum() >= 1
    assert cleaned["payer_code"].isna().sum() >= 1


def test_missing_categories_are_added(synthetic_encounters):
    cleaned = replace_missing_markers(synthetic_encounters)
    result = add_missing_categories(cleaned)
    assert "payer_code_missing" in result
    assert "medical_specialty_missing" in result
    assert (result["payer_code"] == "Unknown").any()


def test_invalid_gender_and_deceased_removal(synthetic_encounters):
    frame = replace_missing_markers(synthetic_encounters)
    frame, invalid_count = remove_invalid_gender(frame)
    assert invalid_count > 0
    assert "Unknown/Invalid" not in set(frame["gender"])
    frame, removed = remove_ineligible_discharges(frame)
    assert removed > 0


def test_duplicate_and_patient_deduplication(synthetic_encounters):
    frame = synthetic_encounters.copy()
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    frame, removed = deduplicate_encounters(frame)
    assert removed >= 1
    assert not frame["patient_nbr"].duplicated().any()
