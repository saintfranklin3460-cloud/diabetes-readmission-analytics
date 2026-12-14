"""Privacy-preserving JSON-line audit logging utilities."""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from types import TracebackType
from typing import Any, Self, TypeVar

import pandas as pd

from src.config import LOGS_DIR, PRIVACY_AUDIT_LOG

F = TypeVar("F", bound=Callable[..., Any])
MAX_LOG_BYTES = 5 * 1024 * 1024
LOG_BACKUP_COUNT = 5


def utc_now() -> str:
    """Return an ISO 8601 UTC timestamp."""
    return datetime.now(UTC).isoformat()


def sha256_file(path: Path | str) -> str | None:
    """Hash a file without reading or logging data values."""
    file_path = Path(path)
    if not file_path.is_file():
        return None
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configure_audit_logger() -> logging.Logger:
    """Configure and return the privacy audit logger."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("privacy_audit")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    desired_path = str(Path(PRIVACY_AUDIT_LOG).resolve())
    existing_paths = {
        str(getattr(handler, "baseFilename", "")).lower()
        for handler in logger.handlers
        if isinstance(handler, RotatingFileHandler)
    }
    if existing_paths and desired_path.lower() not in existing_paths:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)
    if not logger.handlers:
        handler = RotatingFileHandler(
            PRIVACY_AUDIT_LOG,
            maxBytes=MAX_LOG_BYTES,
            backupCount=LOG_BACKUP_COUNT,
            encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    return logger


def _dataset_rows(dataset: Any) -> int | None:
    if isinstance(dataset, pd.DataFrame):
        return len(dataset)
    if isinstance(dataset, (str, Path)):
        path = Path(dataset)
        if not path.is_file():
            return None
        try:
            if path.suffix.lower() == ".csv":
                return sum(1 for _ in path.open("r", encoding="utf-8")) - 1
            if path.suffix.lower() == ".json":
                value = json.loads(path.read_text(encoding="utf-8"))
                return len(value) if isinstance(value, list) else None
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return None
    return None


def _columns(dataset: Any) -> list[str] | None:
    if isinstance(dataset, pd.DataFrame):
        return [str(column) for column in dataset.columns]
    return None


def write_audit_entry(entry: Mapping[str, Any]) -> None:
    """Write one sanitized audit entry as JSON."""
    configure_audit_logger().info(json.dumps(dict(entry), sort_keys=True))


class AuditContext:
    """Context manager that records the result or exception of an action."""

    def __init__(
        self,
        action: str,
        dataset_in: str | Path,
        dataset_out: str | Path,
        function_name: str,
        run_id: str | None = None,
        role: str = "viewer",
    ) -> None:
        self.action = action
        self.dataset_in = str(dataset_in)
        self.dataset_out = str(dataset_out)
        self.function_name = function_name
        self.run_id = run_id or os.getenv("BAN6800_RUN_ID", str(uuid.uuid4()))
        self.role = role
        self.input_rows = _dataset_rows(dataset_in)
        self.output_rows = _dataset_rows(dataset_out)
        self.input_columns = _columns(dataset_in)
        self.output_columns = _columns(dataset_out)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        status = "ERROR" if exc_type is not None else "OK"
        entry = self._entry(status, exc)
        write_audit_entry(entry)
        return False

    def set_output(self, output: Any) -> None:
        """Update output row and column metadata from a result."""
        self.output_rows = _dataset_rows(output)
        self.output_columns = _columns(output)

    def set_output_path(self, path: str | Path) -> None:
        """Update output path metadata."""
        self.dataset_out = str(path)
        self.output_rows = _dataset_rows(path)

    def _entry(self, status: str, exc: Any) -> dict[str, Any]:
        input_columns = set(self.input_columns or [])
        output_columns = set(self.output_columns or [])
        return {
            "timestamp_utc": utc_now(),
            "run_id": self.run_id,
            "user": os.getenv("AIRFLOW_USER") or os.getenv("USERNAME") or os.getenv("USER") or "unknown",
            "role": self.role,
            "action": self.action,
            "function": self.function_name,
            "dataset_in": self.dataset_in,
            "dataset_out": self.dataset_out,
            "row_count_in": self.input_rows,
            "row_count_out": self.output_rows,
            "columns_added": sorted(output_columns - input_columns),
            "columns_removed": sorted(input_columns - output_columns),
            "output_sha256": sha256_file(self.dataset_out),
            "status": status,
            "exception": type(exc).__name__ if exc is not None else None,
        }


def audited(
    action: str,
    dataset_in: str | Path,
    dataset_out: str | Path,
) -> Callable[[F], F]:
    """Decorate a data-touching function with privacy-safe audit logging."""

    def decorator(function: F) -> F:
        @functools.wraps(function)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            context = AuditContext(
                action=action,
                dataset_in=dataset_in,
                dataset_out=dataset_out,
                function_name=function.__module__ + "." + function.__name__,
            )
            with context:
                result = function(*args, **kwargs)
                context.set_output(result)
                if isinstance(result, (str, Path)):
                    context.set_output_path(result)
                return result

        return wrapper  # type: ignore[return-value]

    return decorator
