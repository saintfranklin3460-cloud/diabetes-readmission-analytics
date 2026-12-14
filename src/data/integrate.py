"""Integration of stacked UCI ID mapping tables."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config import (
    ID_MAPPING_COLUMN_NAMES,
    RAW_IDS_MAPPING,
)
from src.governance.audit_logger import audited

LOGGER = logging.getLogger(__name__)


def parse_id_mapping_tables(path: str | Path) -> dict[str, pd.DataFrame]:
    """Parse the three stacked mapping tables in IDS_mapping.csv."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"ID mapping file not found: {source}")

    mappings: dict[str, pd.DataFrame] = {}
    current_name: str | None = None
    current_description: str | None = None
    current_rows: list[dict[str, str]] = []

    with source.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line == ",":
                if current_name and current_rows:
                    mappings[current_name] = pd.DataFrame(current_rows)
                    current_rows = []
                current_name = None
                current_description = None
                continue
            if not line:
                if current_name and current_rows:
                    mappings[current_name] = pd.DataFrame(current_rows)
                    current_rows = []
                current_name = None
                current_description = None
                continue
            parts = [part.strip() for part in line.split(",")]
            if len(parts) >= 2 and (
                parts[1].endswith("_description") or parts[1] == "description"
            ):
                if current_name and current_rows:
                    mappings[current_name] = pd.DataFrame(current_rows)
                current_name = parts[0]
                current_description = (
                    f"{current_name}_description"
                    if parts[1] == "description"
                    else parts[1]
                )
                current_rows = []
                continue
            if current_name and current_description and len(parts) >= 2:
                current_rows.append(
                    {
                        current_name: parts[0],
                        current_description: ",".join(parts[1:]).strip(),
                    }
                )
    if current_name and current_rows:
        mappings[current_name] = pd.DataFrame(current_rows)
    return mappings


def join_mapping(
    frame: pd.DataFrame,
    mapping_frame: pd.DataFrame,
    id_column: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Join one ID mapping table and collect unmapped values."""
    description_column = f"{id_column}_description"
    if description_column not in mapping_frame:
        raise KeyError(f"Mapping description missing: {description_column}")
    mapping = mapping_frame[[id_column, description_column]].copy()
    mapping[id_column] = pd.to_numeric(mapping[id_column], errors="coerce")

    integrated = frame.copy()
    integrated["_integration_id"] = pd.to_numeric(
        integrated[id_column],
        errors="coerce",
    )
    integrated = integrated.merge(
        mapping,
        left_on="_integration_id",
        right_on=id_column,
        how="left",
        suffixes=("", "_mapping"),
    )
    integrated = integrated.drop(columns=["_integration_id"])
    unmapped = sorted(
        {
            str(value)
            for value in integrated[id_column].loc[
                integrated[description_column].isna()
            ].tolist()
        }
    )
    return integrated, unmapped


@audited("INTEGRATE", "transformed_interim", "integrated_interim")
def integrate_id_mappings(
    frame: pd.DataFrame,
    mapping_path: str | Path = RAW_IDS_MAPPING,
) -> pd.DataFrame:
    """Join all available human-readable ID labels to transformed data."""
    mappings = parse_id_mapping_tables(mapping_path)
    integrated = frame.copy()
    for id_column in ID_MAPPING_COLUMN_NAMES:
        if id_column not in integrated:
            continue
        mapping = mappings.get(id_column)
        if mapping is None:
            LOGGER.warning("No ID mapping table found for %s", id_column)
            continue
        integrated, unmapped = join_mapping(integrated, mapping, id_column)
        if unmapped:
            LOGGER.warning("Unmapped %s IDs: %s", id_column, unmapped)
    return integrated
