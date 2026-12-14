"""Tests for raw ingestion validation and checksums."""

from __future__ import annotations

import json
import os

import pandas as pd
import pytest

import src.data.ingest as ingest
from src.data.ingest import load_raw_csv


def test_load_raw_csv_rejects_wrong_shape(tmp_path):
    path = tmp_path / "raw.csv"
    pd.DataFrame({"encounter_id": [1], "patient_nbr": [2]}).to_csv(
        path,
        index=False,
    )
    with pytest.raises(ValueError, match="Unexpected raw shape"):
        load_raw_csv(path)


def test_write_checksums_overwrites_read_only_checksum_file(tmp_path, monkeypatch):
    source = tmp_path / "raw.csv"
    source.write_text("value\n1\n", encoding="utf-8")
    checksum_file = tmp_path / "CHECKSUMS.json"
    checksum_file.write_text("{}", encoding="utf-8")
    os.chmod(checksum_file, 0o444)
    monkeypatch.setattr(ingest, "CHECKSUMS_FILE", checksum_file)

    checksums = ingest._write_checksums([source])

    assert json.loads(checksum_file.read_text(encoding="utf-8")) == checksums
