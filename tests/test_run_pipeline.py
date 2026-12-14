"""Tests for the plain pipeline runner."""

from __future__ import annotations

import pandas as pd

import src.run_pipeline as pipeline


def test_run_pipeline_continues_when_bias_audit_fails(
    tmp_path,
    monkeypatch,
    caplog,
):
    frame = pd.DataFrame({"readmit_30d": [0, 1]})
    exported = []

    monkeypatch.setattr(pipeline, "ingest_raw_data", lambda: (frame, frame))
    monkeypatch.setattr(
        pipeline,
        "validate_raw",
        lambda *_args: {"success": True},
    )
    monkeypatch.setattr(pipeline, "clean_data", lambda data: data)
    monkeypatch.setattr(pipeline, "transform_data", lambda data: data)
    monkeypatch.setattr(pipeline, "integrate_id_mappings", lambda data: data)
    monkeypatch.setattr(
        pipeline,
        "anonymize_data",
        lambda data: (data, {}),
    )
    monkeypatch.setattr(
        pipeline,
        "detect_bias",
        lambda *_args, **_kwargs: {"status": "fail"},
    )
    monkeypatch.setattr(
        pipeline,
        "_write_intermediate_csv",
        lambda _data: tmp_path / "anonymized.csv",
    )
    monkeypatch.setattr(
        pipeline,
        "validate_processed",
        lambda *_args: {"success": True},
    )
    monkeypatch.setattr(
        pipeline,
        "export_dataset",
        lambda data: exported.append(data),
    )
    monkeypatch.setattr(pipeline, "write_run_summary", lambda _summary: None)
    monkeypatch.setattr(pipeline, "log_mlflow_metrics", lambda _summary: None)

    summary = pipeline.run_pipeline()

    assert exported == [frame]
    assert summary["bias_status"] == "fail"
    assert "continuing pipeline" in caplog.text
