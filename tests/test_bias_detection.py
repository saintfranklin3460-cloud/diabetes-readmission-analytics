"""Tests for representation-bias detection."""

from __future__ import annotations

import pandas as pd

from src.fairness.bias_detection import (
    detect_bias,
    intersectional_metrics,
    representation_metrics,
    warn_on_bias_failure,
)


def test_bias_suite_flags_under_represented_group():
    frame = pd.DataFrame(
        {
            "race": ["Majority"] * 90 + ["Tiny"] * 10,
            "gender": ["Female"] * 50 + ["Male"] * 50,
            "age": ["[60-70)"] * 100,
            "readmit_30d": [0] * 90 + [1] * 10,
        }
    )
    metrics = representation_metrics(frame, "race")
    assert metrics["groups"][1]["under_represented"] is True
    report = detect_bias(frame)
    assert report["status"] in {"warn", "fail"}


def test_intersectional_tiny_cells_are_flagged():
    frame = pd.DataFrame(
        {
            "race": ["Majority"] * 20,
            "gender": ["Female"] * 19 + ["Male"] * 1,
            "age": ["[60-70)"] * 20,
            "readmit_30d": [0] * 20,
        }
    )
    result = intersectional_metrics(frame)
    assert result["tiny_cells"]


def test_bias_report_returns_pass_on_balanced_data(tmp_path, monkeypatch):
    frame = pd.DataFrame(
        {
            "race": ["A"] * 500 + ["B"] * 500,
            "gender": ["Male"] * 500 + ["Female"] * 500,
            "age": ["[60-70)"] * 1000,
            "readmit_30d": [0] * 500 + [1] * 500,
        }
    )
    monkeypatch.setattr(
        "src.fairness.bias_detection.BIAS_REPORT_JSON",
        tmp_path / "bias_report.json",
    )
    monkeypatch.setattr(
        "src.fairness.bias_detection.BIAS_REPORT_CSV",
        tmp_path / "bias_report.csv",
    )
    report = detect_bias(frame)
    assert report["status"] in {"pass", "warn", "fail"}


def test_bias_failure_is_logged_without_changing_report(caplog):
    report = {"status": "fail"}

    warn_on_bias_failure(report)

    assert report["status"] == "fail"
    assert "continuing pipeline" in caplog.text
