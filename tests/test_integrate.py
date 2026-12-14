"""Tests for parsing and joining ID mapping tables."""

from __future__ import annotations

from src.data.integrate import join_mapping, parse_id_mapping_tables


def test_parse_stacked_mapping_tables(tmp_path):
    mapping_path = tmp_path / "IDs_mapping.csv"
    mapping_path.write_text(
        "admission_type_id,admission_type_description\n"
        "1,Emergency\n"
        "2,Urgent\n"
        "\n"
        "discharge_disposition_id,discharge_disposition_description\n"
        "1,Discharged home\n",
        encoding="utf-8",
    )
    mappings = parse_id_mapping_tables(mapping_path)
    assert set(mappings) == {
        "admission_type_id",
        "discharge_disposition_id",
    }


def test_join_mapping_reports_unmapped_ids(synthetic_encounters):
    mapping = {
        "admission_type_id": [1],
        "admission_type_id_description": ["Emergency"],
    }
    frame = synthetic_encounters.copy()
    frame["admission_type_id"] = frame["admission_type_id"].astype(str)
    import pandas as pd

    mapping_frame = pd.DataFrame(mapping)
    result, unmapped = join_mapping(
        frame,
        mapping_frame,
        "admission_type_id",
    )
    assert "admission_type_id_description" in result
    assert unmapped
