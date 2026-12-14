"""Anonymisation and pseudonymisation utilities."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable

import pandas as pd

from src.config import (
    KANONYMITY_MINIMUM_K,
    PSEUDONYM_SALT_ENV,
    RARE_CATEGORY_MINIMUM_K,
    REPORTS_DIR,
)
from src.governance.access_control import require_role
from src.governance.audit_logger import audited

PII_PATTERNS = {
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "phone": re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
}


def pseudonymize_value(value: object, column: str, salt: str) -> str:
    """Return a deterministic salted SHA-256 pseudonym."""
    if salt is None or not str(salt).strip():
        raise ValueError(
            f"Missing required salt environment variable: {PSEUDONYM_SALT_ENV}"
        )
    normalized = f"{column}:{'' if pd.isna(value) else str(value)}"
    payload = f"{salt}\0{normalized}".encode()
    return hashlib.sha256(payload).hexdigest()


@audited("ANONYMIZE", "integrated_interim", "anonymized_interim")
@require_role("anonymize")
def pseudonymize_identifiers(
    frame: pd.DataFrame,
    salt: str | None = None,
) -> pd.DataFrame:
    """Replace encounter and patient identifiers with salted pseudonyms."""
    resolved_salt = salt if salt is not None else os.getenv(PSEUDONYM_SALT_ENV)
    if resolved_salt is None or not resolved_salt.strip():
        raise ValueError(
            f"Missing required salt environment variable: {PSEUDONYM_SALT_ENV}"
        )

    anonymized = frame.copy()
    if "encounter_id" in anonymized:
        anonymized["enc_pseudo_id"] = anonymized["encounter_id"].map(
            lambda value: pseudonymize_value(value, "encounter_id", resolved_salt)
        )
    if "patient_nbr" in anonymized:
        anonymized["pat_pseudo_id"] = anonymized["patient_nbr"].map(
            lambda value: pseudonymize_value(value, "patient_nbr", resolved_salt)
        )
    anonymized = anonymized.drop(
        columns=[column for column in ("encounter_id", "patient_nbr") if column in anonymized]
    )
    return anonymized


def coarsen_rare_categories(
    frame: pd.DataFrame,
    columns: Iterable[str] = (
        "race",
        "medical_specialty",
        "diag_1_group",
        "diag_2_group",
        "diag_3_group",
    ),
    minimum_k: int = RARE_CATEGORY_MINIMUM_K,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Replace categories with fewer than minimum_k records by 'Other'."""
    coarsened = frame.copy()
    changed: dict[str, list[str]] = {}
    for column in columns:
        if column not in coarsened:
            continue
        counts = coarsened[column].fillna("Unknown").value_counts(dropna=False)
        rare_values = sorted(
            str(value)
            for value, count in counts.items()
            if int(count) < minimum_k
        )
        if rare_values:
            rare_set = set(rare_values)
            coarsened[column] = coarsened[column].map(
                lambda value, values=rare_set: (
                    "Other"
                    if str(value if not pd.isna(value) else "Unknown") in values
                    else value
                )
            )
        changed[column] = rare_values
    return coarsened, changed


def check_k_anonymity(
    frame: pd.DataFrame,
    quasi_identifiers: Iterable[str] = ("race", "gender", "age"),
    minimum_k: int = KANONYMITY_MINIMUM_K,
) -> dict[str, object]:
    """Check equivalence-class sizes on race, gender, and age."""
    available = [column for column in quasi_identifiers if column in frame]
    if not available:
        return {
            "passed": True,
            "minimum_k": minimum_k,
            "violating_equivalence_classes": 0,
            "minimum_observed_size": None,
            "quasi_identifiers": [],
        }
    equivalence_sizes = (
        frame.groupby(available, dropna=False, sort=False).size()
    )
    violating_count = int((equivalence_sizes < minimum_k).sum())
    minimum_observed = int(equivalence_sizes.min()) if len(equivalence_sizes) else 0
    return {
        "passed": violating_count == 0,
        "minimum_k": minimum_k,
        "violating_equivalence_classes": violating_count,
        "minimum_observed_size": minimum_observed,
        "quasi_identifiers": available,
    }


def scan_for_pii(
    frame: pd.DataFrame,
    patterns: dict[str, re.Pattern[str]] | None = None,
) -> dict[str, list[str]]:
    """Scan text columns for direct PII patterns and name-like column names."""
    active_patterns = patterns or PII_PATTERNS
    violations: dict[str, list[str]] = {}
    for column in frame.select_dtypes(include=["object", "string"]).columns:
        matches: set[str] = set()
        normalized_name = str(column).lower()
        if any(token in normalized_name for token in ("name", "ssn", "phone", "email")):
            matches.add("name_or_contact_column")
        for text in frame[column].dropna().astype(str):
            for pii_type, pattern in active_patterns.items():
                if pattern.search(text):
                    matches.add(pii_type)
        if matches:
            violations[str(column)] = sorted(matches)
    return violations


def assert_no_pii(frame: pd.DataFrame) -> None:
    """Raise if any direct PII pattern or identifier remains."""
    violations = scan_for_pii(frame)
    prohibited = {"encounter_id", "patient_nbr"}
    remaining = sorted(prohibited.intersection(frame.columns))
    if violations or remaining:
        raise ValueError(
            "Direct identifiers or PII remain "
            f"(columns={remaining}, text_columns={sorted(violations)})"
        )


@audited("ANONYMIZE", "integrated_interim", "anonymized_interim")
@require_role("anonymize")
def anonymize_data(
    frame: pd.DataFrame,
    salt: str | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Apply pseudonymisation, rare-category coarsening, and PII checks."""
    anonymized = pseudonymize_identifiers(frame, salt=salt)
    anonymized, rare_categories = coarsen_rare_categories(anonymized)
    k_result = check_k_anonymity(anonymized)
    pii_violations = scan_for_pii(anonymized)
    report: dict[str, object] = {
        "rare_categories_replaced": rare_categories,
        "k_anonymity": k_result,
        "pii_violations": pii_violations,
    }

    report_path = REPORTS_DIR / "anonymization_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if pii_violations:
        raise ValueError("PII patterns remain after anonymisation")
    return anonymized, report
