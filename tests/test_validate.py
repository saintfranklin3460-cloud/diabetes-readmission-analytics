"""Tests for raw and processed data validation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.validate import (
    validate_processed,
    validate_processed_frame,
    validate_raw_frame,
)


def test_validate_raw_accepts_valid_synthetic_frame(synthetic_encounters):
    frame = pd.concat(
        [
            synthetic_encounters.assign(
                encounter_id=synthetic_encounters["encounter_id"] + (batch * 600)
            )
            for batch in range(167)
        ],
        ignore_index=True,
    )
    frame["readmitted"] = "<30"
    frame.loc[1:, "readmitted"] = ["NO"] * (len(frame) - 1)
    result = validate_raw_frame(frame)
    assert result["success"] is True


def test_validate_raw_rejects_corrupted_value(synthetic_encounters):
    frame = synthetic_encounters.copy()
    frame.loc[0, "readmitted"] = "corrupted"
    result = validate_raw_frame(frame)
    assert result["success"] is False


def test_validate_processed_accepts_model_ready_frame(synthetic_encounters):
    row_count = 5001
    frame = pd.DataFrame(
        {
            "enc_pseudo_id": [f"enc-{index}" for index in range(row_count)],
            "pat_pseudo_id": [f"pat-{index}" for index in range(row_count)],
            "readmit_30d": [1 if index % 20 == 0 else 0 for index in range(row_count)],
            "time_in_hospital": [3] * row_count,
            "num_medications": [5] * row_count,
            "number_inpatient": [1] * row_count,
        }
    )
    result = validate_processed_frame(frame)
    assert result["success"] is True


def test_validate_processed_fails_corrupted_data(tmp_path):
    frame = pd.DataFrame(
        {
            "enc_pseudo_id": ["enc-1", "enc-2"],
            "pat_pseudo_id": ["pat-1", "pat-2"],
            "readmit_30d": [0, 2],
            "time_in_hospital": [1, 99],
            "num_medications": [-1, 5],
            "number_inpatient": [-1, 1],
        }
    )
    path = tmp_path / "corrupted.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(RuntimeError, match="Critical processed"):
        validate_processed(path)
