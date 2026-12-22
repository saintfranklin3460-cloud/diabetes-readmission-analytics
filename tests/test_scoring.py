"""Tests for the dashboard scoring wrapper."""

from __future__ import annotations

from dashboard.components.scoring import percentile, risk_band, sanitize_profile


def test_risk_band_boundaries() -> None:
    assert risk_band(0.32) == "low"
    assert risk_band(0.33) == "medium"
    assert risk_band(0.66) == "medium"
    assert risk_band(0.67) == "high"


def test_percentile_is_monotonic() -> None:
    cut_points = [0.2, 0.3, 0.4, 0.5]
    assert percentile(0.1, cut_points) <= percentile(0.35, cut_points)
    assert percentile(0.35, cut_points) <= percentile(0.9, cut_points)


def test_unknown_categories_are_handled() -> None:
    clean = sanitize_profile(
        {
            "A1Cresult": "not-a-real-category",
            "diabetesMed": "unknown",
            "number_inpatient": -20,
        }
    )
    assert clean["A1Cresult"] in ("Norm", ">7", ">8", "Unknown")
    assert clean["diabetesMed"] in ("No", "Yes")
    assert clean["number_inpatient"] >= 0


def test_changed_numeric_input_changes_score() -> None:
    from dashboard.components.scoring import score_profile

    low = score_profile(
        {
            "number_inpatient": 0,
            "number_emergency": 0,
            "age": "[50-60)",
        }
    )
    high = score_profile(
        {
            "number_inpatient": 4,
            "number_emergency": 3,
            "age": "[80-90)",
        }
    )
    assert high["risk_score"] > low["risk_score"]
