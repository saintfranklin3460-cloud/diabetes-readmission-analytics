"""Tests for pseudonymisation and k-anonymity safeguards."""

from __future__ import annotations

import pytest

from src.config import PSEUDONYM_SALT_ENV
from src.data.anonymize import (
    anonymize_data,
    assert_no_pii,
    check_k_anonymity,
    coarsen_rare_categories,
    pseudonymize_identifiers,
    scan_for_pii,
)


@pytest.fixture(autouse=True)
def data_engineer_role(monkeypatch):
    monkeypatch.setenv("BAN6800_ROLE", "data_engineer")


def test_pseudonyms_are_deterministic_and_original_ids_are_removed(
    synthetic_encounters,
):
    first = pseudonymize_identifiers(synthetic_encounters, salt="test-salt")
    second = pseudonymize_identifiers(synthetic_encounters, salt="test-salt")
    different = pseudonymize_identifiers(synthetic_encounters, salt="other-salt")

    assert "encounter_id" not in first
    assert "patient_nbr" not in first
    assert first["enc_pseudo_id"].equals(second["enc_pseudo_id"])
    assert first["pat_pseudo_id"].equals(second["pat_pseudo_id"])
    assert not first["enc_pseudo_id"].equals(different["enc_pseudo_id"])


def test_missing_salt_raises(synthetic_encounters, monkeypatch):
    monkeypatch.delenv(PSEUDONYM_SALT_ENV, raising=False)
    with pytest.raises(ValueError, match="Missing required salt"):
        pseudonymize_identifiers(synthetic_encounters)


def test_rare_categories_are_coarsened(synthetic_encounters):
    frame = synthetic_encounters.copy()
    frame["race"] = ["Rare" if index < 3 else "Common" for index in range(len(frame))]
    coarsened, changed = coarsen_rare_categories(
        frame,
        columns=("race",),
        minimum_k=11,
    )
    assert "race" in changed
    assert set(coarsened["race"]).issubset({"Rare", "Common"}) or "Other" in set(
        coarsened["race"]
    )
    assert "Other" in set(coarsened["race"])


def test_k_anonymity_check_detects_tiny_equivalence_classes():
    frame = __import__("pandas").DataFrame(
        {
            "race": ["Rare", "Common", "Common"],
            "gender": ["Male", "Female", "Female"],
            "age": ["[20-30)", "[60-70)", "[60-70)"],
        }
    )
    result = check_k_anonymity(frame, minimum_k=5)
    assert result["passed"] is False
    assert result["violating_equivalence_classes"] >= 1


def test_pii_scan_and_assertion(synthetic_encounters):
    frame = synthetic_encounters.copy()
    violations = scan_for_pii(frame)
    assert "email" in violations
    with pytest.raises(ValueError, match="PII"):
        assert_no_pii(frame)


def test_anonymize_requires_authorised_role(synthetic_encounters, monkeypatch):
    monkeypatch.setenv("BAN6800_ROLE", "viewer")
    with pytest.raises(PermissionError):
        anonymize_data(synthetic_encounters, salt="test-salt")
