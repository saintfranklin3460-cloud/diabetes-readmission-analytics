"""Privacy and schema checks for committed dashboard assets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_ROOT / "dashboard" / "assets"
FORBIDDEN_COLUMNS = {
    "patient_nbr",
    "encounter_id",
    "enc_pseudo_id",
    "pat_pseudo_id",
}

REQUIRED_FILES = {
    "model_metrics.json",
    "model_comparison.csv",
    "score_distribution.json",
    "score_deciles.csv",
    "feature_defaults.json",
    "shap_global_summary.json",
    "local_explanation_summary.json",
    "counterfactual_summary.json",
    "fairness_group_metrics.csv",
    "fairness_report.json",
    "mitigation_comparison.json",
    "sensitivity_summary.json",
    "personas.json",
    "assets_manifest.json",
}


def test_required_assets_exist() -> None:
    missing = sorted(name for name in REQUIRED_FILES if not (ASSETS_DIR / name).is_file())
    assert not missing, f"Missing dashboard assets: {missing}"


def test_assets_have_no_patient_identifiers_or_row_level_csvs() -> None:
    for path in ASSETS_DIR.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() == ".csv":
            frame = pd.read_csv(path)
            assert len(frame) <= 500
            assert FORBIDDEN_COLUMNS.isdisjoint(set(frame.columns))


def test_decile_counts_are_suppressed_below_threshold() -> None:
    frame = pd.read_csv(ASSETS_DIR / "score_deciles.csv")
    for value in frame["n"]:
        if str(value).lower() != "suppressed":
            assert int(value) >= 11


def test_fairness_counts_are_suppressed_below_threshold() -> None:
    frame = pd.read_csv(ASSETS_DIR / "fairness_group_metrics.csv")
    for value in frame["count"]:
        if str(value).lower() != "suppressed":
            assert int(value) >= 11


def test_manifest_matches_file_hashes() -> None:
    manifest_path = ASSETS_DIR / "assets_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_by_path = {item["path"]: item for item in manifest["files"]}
    for path in ASSETS_DIR.rglob("*"):
        if not path.is_file() or path.name == "assets_manifest.json":
            continue
        relative = path.relative_to(ASSETS_DIR).as_posix()
        item = manifest_by_path[relative]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert item["sha256"] == digest
        assert item["size_bytes"] == path.stat().st_size
