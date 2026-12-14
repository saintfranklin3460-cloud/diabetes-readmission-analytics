"""Ingestion of the UCI diabetes dataset and mapping tables."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve

import pandas as pd

from src.config import (
    CHECKSUMS_FILE,
    RAW_DATA_DIR,
    RAW_DIABETIC_DATA,
    RAW_EXPECTED_SHAPE,
    RAW_IDS_MAPPING,
    UCI_DIABETIC_DATA_URL,
    UCI_IDS_MAPPING_URL,
)
from src.governance.access_control import require_role
from src.governance.audit_logger import audited


def _sha256(path: Path) -> str:
    """Compute a file SHA-256 checksum."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(destination: Path, url: str) -> bool:
    """Download a source file if it is not already available locally."""
    if destination.is_file():
        return True
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        if url.lower().endswith(".zip"):
            with tempfile.TemporaryDirectory() as temp_dir:
                archive_path = Path(temp_dir) / "source.zip"
                urlretrieve(url, archive_path)
                with zipfile.ZipFile(archive_path) as archive:
                    archive_names = set(archive.namelist())
                    requested_name = destination.name
                    candidates = [
                        name
                        for name in archive_names
                        if Path(name).name.lower() == requested_name.lower()
                    ]
                    if not candidates:
                        return False
                    with archive.open(candidates[0]) as source:
                        destination.write_bytes(source.read())
            return destination.is_file()
        urlretrieve(url, destination)
        return True
    except (OSError, URLError):
        destination.unlink(missing_ok=True)
        return False


def load_raw_csv(path: str | Path) -> pd.DataFrame:
    """Load and validate a raw CSV file."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Raw data file not found: {source}")
    frame = pd.read_csv(source)
    if "encounter_id" in frame.columns and tuple(frame.shape) != RAW_EXPECTED_SHAPE:
        raise ValueError(
            f"Unexpected raw shape {frame.shape}; "
            f"expected {RAW_EXPECTED_SHAPE}"
        )
    return frame


def _write_checksums(files: list[Path]) -> dict[str, str]:
    """Write SHA-256 checksums and return the aggregate metadata."""
    CHECKSUMS_FILE.parent.mkdir(parents=True, exist_ok=True)
    checksums = {
        path.name: _sha256(path)
        for path in files
        if path.is_file()
    }
    if CHECKSUMS_FILE.exists():
        os.chmod(CHECKSUMS_FILE, 0o666)
    CHECKSUMS_FILE.write_text(
        json.dumps(checksums, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return checksums


@audited("READ", RAW_DATA_DIR, RAW_DATA_DIR)
@require_role("ingest")
def ingest_raw_data(
    diabetic_url: str = UCI_DIABETIC_DATA_URL,
    mapping_url: str = UCI_IDS_MAPPING_URL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download or load raw UCI datasets and make them read-only."""
    if not _download(RAW_DIABETIC_DATA, diabetic_url):
        raise FileNotFoundError(
            f"Could not download diabetic data or locate {RAW_DIABETIC_DATA}"
        )
    if not _download(RAW_IDS_MAPPING, mapping_url):
        raise FileNotFoundError(
            f"Could not download mapping data or locate {RAW_IDS_MAPPING}"
        )

    diabetic = load_raw_csv(RAW_DIABETIC_DATA)
    mapping = pd.read_csv(RAW_IDS_MAPPING)
    _write_checksums([RAW_DIABETIC_DATA, RAW_IDS_MAPPING])

    for path in (RAW_DIABETIC_DATA, RAW_IDS_MAPPING, CHECKSUMS_FILE):
        if path.is_file():
            os.chmod(path, 0o444)
    return diabetic, mapping
