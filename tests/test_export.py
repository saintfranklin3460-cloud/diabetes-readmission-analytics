"""Tests for export and lineage generation."""

from __future__ import annotations

import json

import pandas as pd

from src.data.export import build_lineage, export_dataset


def test_build_lineage_contains_derived_columns():
    frame = pd.DataFrame(
        {
            "enc_pseudo_id": ["enc-1"],
            "pat_pseudo_id": ["pat-1"],
            "readmit_30d": [1],
            "age_midpoint": [65.0],
        }
    )
    lineage = build_lineage(frame)
    assert lineage["columns"]["readmit_30d"]["derived"] is True
    assert lineage["columns"]["enc_pseudo_id"]["anonymised"] is True


def test_export_writes_parquet_csv_and_lineage(tmp_path, monkeypatch):
    monkeypatch.setenv("BAN6800_ROLE", "data_engineer")
    frame = pd.DataFrame(
        {
            "enc_pseudo_id": [f"enc-{index}" for index in range(600)],
            "pat_pseudo_id": [f"pat-{index // 2}" for index in range(600)],
            "readmit_30d": [index % 2 for index in range(600)],
        }
    )
    result = export_dataset(
        frame,
        parquet_path=tmp_path / "dataset.parquet",
        csv_path=tmp_path / "dataset.csv",
        lineage_path=tmp_path / "lineage.json",
    )
    assert result["rows"] == 600
    assert (tmp_path / "dataset.parquet").is_file()
    assert (tmp_path / "dataset.csv").is_file()
    assert json.loads((tmp_path / "lineage.json").read_text())
