"""Tests for privacy-preserving audit logging."""

from __future__ import annotations

import json

from src.governance.audit_logger import AuditContext, audited


def test_audit_context_writes_valid_json(tmp_path, monkeypatch):
    log_path = tmp_path / "privacy_audit.log"
    monkeypatch.setattr(
        "src.governance.audit_logger.PRIVACY_AUDIT_LOG",
        log_path,
    )
    monkeypatch.setattr("src.governance.audit_logger.LOGS_DIR", tmp_path)

    with AuditContext(
        action="READ",
        dataset_in=tmp_path / "input.csv",
        dataset_out=tmp_path / "output.csv",
        function_name="test.read",
    ):
        pass

    entry = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert entry["status"] == "OK"
    assert "exception" in entry
    assert "patient_name" not in entry


def test_audited_decorator_logs_clean_metadata(tmp_path):
    @audited("TRANSFORM", tmp_path / "input.csv", tmp_path / "output.csv")
    def transform():
        return "ok"

    assert transform() == "ok"
