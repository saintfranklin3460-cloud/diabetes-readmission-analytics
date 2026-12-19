"""Fairlearn-based subgroup metrics and aggregate confidence intervals."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from sklearn.metrics import precision_score


GROUP_METRICS = (
    "count",
    "base_rate",
    "selection_rate",
    "recall",
    "false_positive_rate",
    "precision",
)


def _count(y_true: np.ndarray, y_pred: np.ndarray) -> int:
    return int(len(y_true))


def _base_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true))


def _precision(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(precision_score(y_true, y_pred, zero_division=0))


def _group_rates(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate aggregate classification rates for one subgroup."""
    negatives = y_true == 0
    positives = y_true == 1
    predicted_positive = y_pred == 1
    tp = int(np.sum(positives & predicted_positive))
    fp = int(np.sum(negatives & predicted_positive))
    positive_count = int(np.sum(positives))
    negative_count = int(np.sum(negatives))
    predicted_count = int(np.sum(predicted_positive))
    return {
        "base_rate": float(np.mean(y_true)),
        "selection_rate": float(np.mean(y_pred)),
        "recall": float(tp / positive_count) if positive_count else 0.0,
        "false_positive_rate": float(fp / negative_count) if negative_count else 0.0,
        "precision": float(tp / predicted_count) if predicted_count else 0.0,
    }


def _disparities(group_rates: dict[str, dict[str, float]]) -> dict[str, float | None]:
    """Derive group gaps and selection-rate ratios from group metrics."""
    if not group_rates:
        raise ValueError("At least one sensitive group is required")
    selection_rates = [item["selection_rate"] for item in group_rates.values()]
    recalls = [item["recall"] for item in group_rates.values()]
    false_positive_rates = [
        item["false_positive_rate"] for item in group_rates.values()
    ]
    selection_max = max(selection_rates)
    selection_min = min(selection_rates)
    dp_ratio = selection_min / selection_max if selection_max > 0 else None
    equal_opportunity_difference = max(recalls) - min(recalls)
    false_positive_rate_difference = (
        max(false_positive_rates) - min(false_positive_rates)
    )
    return {
        "demographic_parity_difference": selection_max - selection_min,
        "demographic_parity_ratio": dp_ratio,
        "equalized_odds_difference": max(
            equal_opportunity_difference,
            false_positive_rate_difference,
        ),
        "equal_opportunity_difference": equal_opportunity_difference,
        "disparate_impact_ratio": dp_ratio,
    }


def _confidence_interval(values: list[float]) -> dict[str, float | int] | None:
    if not values:
        return None
    lower, upper = np.percentile(values, [2.5, 97.5])
    return {
        "lower": float(lower),
        "upper": float(upper),
        "valid_replicates": len(values),
    }


def _bootstrap_intervals(
    truth: np.ndarray,
    predictions: np.ndarray,
    groups: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> tuple[
    dict[str, dict[str, dict[str, float | int] | None]],
    dict[str, dict[str, float | int] | None],
]:
    """Bootstrap within groups to retain each subgroup's sample size."""
    group_indices = {
        str(group): np.flatnonzero(groups == group)
        for group in sorted(set(groups.tolist()))
    }
    rng = np.random.default_rng(seed)
    group_samples: dict[str, dict[str, list[float]]] = {
        group: {metric: [] for metric in GROUP_METRICS if metric != "count"}
        for group in group_indices
    }
    disparity_samples: dict[str, list[float]] = {
        metric: []
        for metric in (
            "demographic_parity_difference",
            "demographic_parity_ratio",
            "equalized_odds_difference",
            "equal_opportunity_difference",
            "disparate_impact_ratio",
        )
    }

    for _ in range(n_bootstrap):
        replicate_rates: dict[str, dict[str, float]] = {}
        for group, indices in group_indices.items():
            sampled_indices = rng.choice(indices, size=len(indices), replace=True)
            rates = _group_rates(truth[sampled_indices], predictions[sampled_indices])
            replicate_rates[group] = rates
            for metric, value in rates.items():
                group_samples[group][metric].append(value)

        for metric, value in _disparities(replicate_rates).items():
            if value is not None:
                disparity_samples[metric].append(value)

    group_intervals = {
        group: {
            metric: _confidence_interval(samples)
            for metric, samples in metrics.items()
        }
        for group, metrics in group_samples.items()
    }
    disparity_intervals = {
        metric: _confidence_interval(samples)
        for metric, samples in disparity_samples.items()
    }
    return group_intervals, disparity_intervals


def evaluate_group_fairness(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    sensitive_features: pd.Series,
    attribute: str,
    min_group_count: int = 500,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Use Fairlearn MetricFrame to summarize subgroup performance and disparity."""
    truth = np.asarray(y_true, dtype=int)
    predictions = np.asarray(y_pred, dtype=int)
    if truth.ndim != 1 or predictions.ndim != 1 or truth.shape != predictions.shape:
        raise ValueError("Labels and predictions must be matching one-dimensional arrays")
    if len(sensitive_features) != len(truth):
        raise ValueError("Sensitive features must match the label count")
    if len(truth) == 0 or not set(np.unique(truth)).issubset({0, 1}):
        raise ValueError("Labels must be a non-empty binary array")
    if not set(np.unique(predictions)).issubset({0, 1}):
        raise ValueError("Predictions must be binary")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least one")
    if min_group_count < 1:
        raise ValueError("min_group_count must be at least one")

    groups = (
        sensitive_features.astype("object")
        .where(sensitive_features.notna(), "Unknown")
        .astype(str)
        .to_numpy()
    )
    metric_frame = MetricFrame(
        metrics={
            "count": _count,
            "base_rate": _base_rate,
            "selection_rate": selection_rate,
            "recall": true_positive_rate,
            "false_positive_rate": false_positive_rate,
            "precision": _precision,
        },
        y_true=truth,
        y_pred=predictions,
        sensitive_features=groups,
    )
    by_group = metric_frame.by_group
    group_rates: dict[str, dict[str, float]] = {}
    group_counts: dict[str, int] = {}
    for group, row in by_group.iterrows():
        group_name = str(group)
        group_counts[group_name] = int(row["count"])
        group_rates[group_name] = {
            metric: float(row[metric])
            for metric in GROUP_METRICS
            if metric != "count"
        }

    intervals_by_group, disparity_intervals = _bootstrap_intervals(
        truth,
        predictions,
        groups,
        n_bootstrap,
        seed,
    )
    group_rows = []
    for group, rates in group_rates.items():
        count = group_counts[group]
        group_rows.append(
            {
                "group": group,
                "count": count,
                **rates,
                "confidence": (
                    "low confidence" if count < min_group_count else "standard"
                ),
                "confidence_intervals_95": intervals_by_group[group],
            }
        )

    disparities = _disparities(group_rates)
    summary = {
        **disparities,
        "confidence_intervals_95": disparity_intervals,
        "disparate_impact_flag": (
            disparities["disparate_impact_ratio"] is not None
            and disparities["disparate_impact_ratio"] < 0.80
        ),
        "equalized_odds_flag": (
            disparities["equalized_odds_difference"] > 0.10
        ),
    }
    return {
        "attribute": attribute,
        "group_metrics": group_rows,
        "summary": summary,
        "low_confidence_group_count": sum(
            row["confidence"] == "low confidence" for row in group_rows
        ),
        "bootstrap_replicates": n_bootstrap,
    }


def plot_group_metrics(
    attribute_results: dict[str, dict[str, Any]],
    figures_dir: Path,
) -> None:
    """Write privacy-safe subgroup selection, recall, and FPR plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_specs: tuple[tuple[str, str, str], ...] = (
        ("selection_rate", "Selection rate", "selection_rate"),
        ("recall", "Readmission recall", "recall"),
        ("false_positive_rate", "False-positive rate", "false_positive_rate"),
    )
    for attribute, result in attribute_results.items():
        rows = result["group_metrics"]
        if not rows:
            continue
        labels = [str(row["group"]) for row in rows]
        for metric, title, filename_metric in plot_specs:
            values = [float(row[metric]) for row in rows]
            figure, axis = plt.subplots(figsize=(max(8, len(labels) * 0.65), 5))
            axis.bar(labels, values, color="#4472C4")
            axis.set_title(f"{title} by {attribute}")
            axis.set_ylabel(title)
            axis.set_ylim(0, 1)
            axis.tick_params(axis="x", labelrotation=35)
            figure.tight_layout()
            figure.savefig(
                figures_dir / f"fairness_{filename_metric}_{attribute}.png",
                dpi=150,
            )
            plt.close(figure)
