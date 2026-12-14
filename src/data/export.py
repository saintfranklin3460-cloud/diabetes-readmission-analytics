"""Export model-ready data and lineage metadata."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.config import (
    FINAL_DATA_CSV,
    FINAL_DATA_PARQUET,
    LINEAGE_JSON,
)
from src.governance.access_control import require_role
from src.governance.audit_logger import audited


def build_lineage(frame: pd.DataFrame) -> dict[str, object]:
    """Build column-level lineage metadata from source columns and transformations."""
    original_ids = {"encounter_id", "patient_nbr"}
    lineage: dict[str, object] = {}
    for column in frame.columns:
        if column in original_ids:
            continue
        if column == "readmit_30d":
            source = ["readmitted"]
            transformation = "Binary target: 1 for <30, else 0"
            step = "transform"
            derived = True
            anonymised = False
        elif column in {"enc_pseudo_id", "pat_pseudo_id"}:
            source = [
                "encounter_id"
                if column == "enc_pseudo_id"
                else "patient_nbr"
            ]
            transformation = "Salted SHA-256 pseudonym; original dropped"
            step = "anonymize"
            derived = True
            anonymised = True
        elif column.endswith("_group"):
            source = [column.replace("_group", "")]
            transformation = "ICD-9 code mapped to clinical category"
            step = "transform"
            derived = True
            anonymised = False
        elif column in {
            "age_midpoint",
            "active_diabetes_medication_count",
            "medication_change_count",
            "total_prior_visits",
            "a1c_tested",
            "glucose_tested",
        }:
            source = ["age"] if column == "age_midpoint" else ["multiple feature columns"]
            transformation = "Derived feature"
            step = "transform"
            derived = True
            anonymised = False
        else:
            source = [column]
            transformation = "Cleaned/integrated without value transformation"
            step = "clean_or_integrate"
            derived = False
            anonymised = column in {"race", "gender", "age"}
        lineage[column] = {
            "source_columns": source,
            "transformation": transformation,
            "step": step,
            "derived": derived,
            "anonymised": anonymised,
        }
    return {"columns": lineage}


def write_lineage_markdown(
    lineage: dict[str, object],
    output_path: str | Path,
) -> None:
    """Generate an aggregate lineage table and Mermaid diagram."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Data Lineage",
        "",
        "| Final column | Source column(s) | Transformation | Step | Derived | Anonymised |",
        "|---|---|---|---|---|---|",
    ]
    columns = lineage["columns"]
    for column, metadata in columns.items():
        source = ", ".join(metadata["source_columns"])
        lines.append(
            f"| `{column}` | {source} | {metadata['transformation']} | "
            f"{metadata['step']} | {metadata['derived']} | {metadata['anonymised']} |"
        )
    lines.extend(
        [
            "",
            "## Pipeline Flow",
            "",
            "```mermaid",
            "flowchart LR",
            "  A[Raw UCI data] --> B[Ingestion]",
            "  B --> C[Cleaning]",
            "  C --> D[Transformation]",
            "  D --> E[ID integration]",
            "  E --> F[Anonymisation]",
            "  F --> G[Validation]",
            "  G --> H[Bias detection]",
            "  H --> I[Processed dataset]",
            "```",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


@audited("EXPORT", "anonymized_processed", "data/processed/readmission_clean")
@require_role("export")
def export_dataset(
    frame: pd.DataFrame,
    parquet_path: str | Path = FINAL_DATA_PARQUET,
    csv_path: str | Path = FINAL_DATA_CSV,
    lineage_path: str | Path = LINEAGE_JSON,
) -> dict[str, object]:
    """Write the final parquet/CSV outputs and lineage metadata."""
    parquet = Path(parquet_path)
    csv = Path(csv_path)
    lineage = Path(lineage_path)
    parquet.parent.mkdir(parents=True, exist_ok=True)

    frame.to_parquet(parquet, index=False)
    frame.to_csv(csv, index=False)
    lineage_payload = build_lineage(frame)
    lineage.write_text(
        json.dumps(lineage_payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_lineage_markdown(
        lineage_payload,
        Path(__file__).resolve().parents[2] / "docs" / "data_lineage.md",
    )
    return {
        "rows": len(frame),
        "columns": len(frame.columns),
        "parquet": str(parquet),
        "csv": str(csv),
        "lineage": str(lineage),
    }
