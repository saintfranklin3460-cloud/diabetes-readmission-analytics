"""Data representation-bias checks.

This module assesses representation and base-rate disparities in the dataset.
It is not a model-fairness evaluation; equalized odds and subgroup recall belong
to Module 4 after a model is trained.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable

import numpy as np
import pandas as pd

from src.config import (
    BIAS_REPORT_CSV,
    BIAS_REPORT_JSON,
    DISPARATE_IMPACT_THRESHOLD,
    MIN_GROUP_COUNT,
    MIN_GROUP_SHARE,
)
from src.governance.audit_logger import audited

LOGGER = logging.getLogger(__name__)


def _fairlearn_count(y_true: pd.Series, y_pred: pd.Series) -> int:
    """Return subgroup size using Fairlearn's two-array metric signature."""
    return int(len(y_true))


def _fairlearn_base_rate(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Return subgroup prevalence using Fairlearn's callable metric API."""
    return float(np.mean(y_true))


def _reference_distribution(
    frame: pd.DataFrame,
    column: str,
) -> dict[str, float]:
    """Return neutral equal-share baseline by observed group."""
    groups = sorted(str(value) for value in frame[column].dropna().unique())
    if not groups:
        return {}
    share = 1.0 / len(groups)
    return {group: share for group in groups}


def representation_metrics(
    frame: pd.DataFrame,
    column: str,
    minimum_share: float = MIN_GROUP_SHARE,
    minimum_count: int = MIN_GROUP_COUNT,
    pre_cleaning: pd.DataFrame | None = None,
) -> dict[str, object]:
    """Compute representation and base-rate metrics for one sensitive feature."""
    if column not in frame:
        raise KeyError(f"Sensitive column missing: {column}")
    working = frame.copy()
    counts = working[column].fillna("Unknown").value_counts(dropna=False)
    total = len(working)
    reference = _reference_distribution(working, column)
    pre_counts = (
        pre_cleaning[column].fillna("Unknown").value_counts(dropna=False)
        if pre_cleaning is not None and column in pre_cleaning
        else None
    )
    rows: list[dict[str, object]] = []
    for group_value, count in counts.items():
        group = str(group_value)
        count_int = int(count)
        share = float(count_int / total) if total else 0.0
        mask = working[column].fillna("Unknown").eq(group)
        base_rate = (
            float(working.loc[mask, "readmit_30d"].mean())
            if "readmit_30d" in working
            else None
        )
        missing_mask = working.isna().any(axis=1)
        missing_rate = (
            float(missing_mask.loc[mask].mean()) if mask.any() else 0.0
        )
        pre_share = (
            float(pre_counts.get(group, 0) / len(pre_cleaning))
            if pre_counts is not None and pre_cleaning is not None
            else None
        )
        underrepresented = (
            share < minimum_share or count_int < minimum_count
        )
        rows.append(
            {
                "feature": column,
                "group": group,
                "count": count_int,
                "share": share,
                "equal_share_reference": reference.get(group),
                "share_vs_equal_reference": (
                    share / reference[group] if reference.get(group) else None
                ),
                "pre_cleaning_share": pre_share,
                "pre_to_post_share_ratio": (
                    share / pre_share
                    if pre_share is not None and pre_share > 0
                    else None
                ),
                "base_rate": base_rate,
                "missingness_rate": missing_rate,
                "under_represented": underrepresented,
            }
        )

    fairlearn_available = False
    try:
        from fairlearn.metrics import MetricFrame

        if "readmit_30d" in working:
            _ = MetricFrame(
                metrics={
                    "count": _fairlearn_count,
                    "base_rate": _fairlearn_base_rate,
                },
                y_true=working["readmit_30d"],
                y_pred=working["readmit_30d"],
                sensitive_features=working[column].fillna("Unknown"),
            )
            fairlearn_available = True
    except ImportError:
        pass

    base_rates = [
        float(row["base_rate"])
        for row in rows
        if row["base_rate"] is not None
    ]
    disparate_ratio = (
        min(base_rates) / max(base_rates)
        if base_rates and max(base_rates) > 0
        else None
    )
    return {
        "feature": column,
        "groups": rows,
        "disparate_impact_base_rate_ratio": disparate_ratio,
        "disparate_impact_flag": (
            disparate_ratio is not None
            and disparate_ratio < DISPARATE_IMPACT_THRESHOLD
        ),
        "fairlearn_available": fairlearn_available,
    }


def intersectional_metrics(
    frame: pd.DataFrame,
    race_column: str = "race",
    gender_column: str = "gender",
    tiny_cell_count: int = 500,
) -> dict[str, object]:
    """Summarize race-by-gender cells and flag tiny intersections."""
    if race_column not in frame or gender_column not in frame:
        return {
            "intersection": "race x gender",
            "cells": [],
            "tiny_cells": [],
        }
    intersections = (
        frame.groupby(
            [race_column, gender_column],
            dropna=False,
        )
        .size()
        .reset_index(name="count")
    )
    cells = [
        {
            "race": str(row[race_column]),
            "gender": str(row[gender_column]),
            "count": int(row["count"]),
        }
        for row in intersections.to_dict("records")
    ]
    tiny = [cell for cell in cells if cell["count"] < tiny_cell_count]
    return {
        "intersection": "race x gender",
        "cells": cells,
        "tiny_cells": tiny,
    }


def overall_status(results: Iterable[dict[str, object]]) -> str:
    """Map bias findings to pass, warn, or fail."""
    representation_results = list(results)
    has_disparate_impact = any(
        bool(metric["disparate_impact_flag"])
        for metric in representation_results
    )
    has_underrepresentation = any(
        bool(group["under_represented"])
        for metric in representation_results
        for group in metric["groups"]
    )
    if has_disparate_impact:
        return "fail"
    if has_underrepresentation:
        return "warn"
    return "pass"


def warn_on_bias_failure(report: dict[str, object]) -> None:
    """Log failed audit findings without treating them as a pipeline gate."""
    if report["status"] == "fail":
        LOGGER.warning(
            "Bias audit returned fail; continuing pipeline. "
            "Review data/reports/bias_report.json before downstream use."
        )


def write_bias_outputs(
    report: dict[str, object],
) -> None:
    """Write bias JSON, aggregate CSV, and matplotlib charts."""
    BIAS_REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    BIAS_REPORT_JSON.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    rows: list[dict[str, object]] = []
    for metric in report["sensitive_metrics"]:
        rows.extend(metric["groups"])
    pd.DataFrame(rows).to_csv(BIAS_REPORT_CSV, index=False)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for feature in report["sensitive_metrics"]:
            labels = [str(group["group"]) for group in feature["groups"]]
            shares = [float(group["share"]) for group in feature["groups"]]
            base_rates = [
                float(group["base_rate"])
                if group["base_rate"] is not None
                else 0.0
                for group in feature["groups"]
            ]

            figure, axis = plt.subplots(figsize=(9, 5))
            axis.bar(labels, shares)
            axis.set_title(f"Representation share: {feature['feature']}")
            axis.set_ylabel("Dataset share")
            figure.tight_layout()
            figure.savefig(
                BIAS_REPORT_JSON.parent
                / f"representation_{feature['feature']}.png",
                dpi=150,
            )
            plt.close(figure)

            figure, axis = plt.subplots(figsize=(9, 5))
            axis.bar(labels, base_rates)
            axis.set_title(f"Readmission base rate: {feature['feature']}")
            axis.set_ylabel("Positive target rate")
            figure.tight_layout()
            figure.savefig(
                BIAS_REPORT_JSON.parent
                / f"base_rate_{feature['feature']}.png",
                dpi=150,
            )
            plt.close(figure)
    except ImportError:
        pass


@audited("TRANSFORM", "processed_data", "data/reports/bias_report.json")
def detect_bias(
    frame: pd.DataFrame,
    pre_cleaning: pd.DataFrame | None = None,
) -> dict[str, object]:
    """Run representation-bias checks on processed data.

    This function does not evaluate model performance or model fairness.
    """
    sensitive_columns = [
        column
        for column in ("race", "gender", "age")
        if column in frame
    ]
    metrics = [
        representation_metrics(frame, column, pre_cleaning=pre_cleaning)
        for column in sensitive_columns
    ]
    intersections = intersectional_metrics(frame)
    status = overall_status(metrics)
    if intersections["tiny_cells"]:
        status = "fail"

    report = {
        "status": status,
        "scope": "representation/data bias only",
        "model_fairness": "not evaluated; belongs to Module 4",
        "sensitive_metrics": metrics,
        "intersectional": intersections,
    }
    write_bias_outputs(report)
    return report
