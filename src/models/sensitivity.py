"""Robustness perturbation tests for the selected readmission model."""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score

from src.explain._common import load_explanation_context
from src.governance.audit_logger import audited
from src.models.config_models import FIGURES_DIR, METRICS_DIR


def perturb_numeric(
    frame: pd.DataFrame,
    level: float,
    seed: int,
    gaussian: bool = False,
) -> pd.DataFrame:
    """Apply relative or Gaussian numeric perturbations without editing categories."""
    if level < 0:
        raise ValueError("Perturbation level must be non-negative")
    perturbed = frame.copy()
    rng = np.random.default_rng(seed)
    for column in perturbed:
        if not pd.api.types.is_numeric_dtype(perturbed[column]):
            continue
        values = pd.to_numeric(perturbed[column], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(values)
        if gaussian:
            values[valid] = values[valid] * (1 + rng.normal(0, level, np.sum(valid)))
        else:
            factors = rng.uniform(1 - level, 1 + level, np.sum(valid))
            values[valid] = values[valid] * factors
        perturbed[column] = values
    return perturbed


def missingify(
    frame: pd.DataFrame,
    fraction: float,
    seed: int,
) -> pd.DataFrame:
    """Randomly replace observed values with missing values."""
    if not 0 <= fraction <= 1:
        raise ValueError("Missing fraction must be between zero and one")
    rng = np.random.default_rng(seed)
    perturbed = frame.copy()
    mask = rng.random(perturbed.shape) < fraction
    perturbed = perturbed.mask(mask)
    return perturbed


def swap_rare_categories(
    frame: pd.DataFrame,
    minimum_count: int = 100,
) -> pd.DataFrame:
    """Replace categorical values occurring less than the minimum count."""
    if minimum_count < 1:
        raise ValueError("minimum_count must be at least one")
    perturbed = frame.copy()
    for column in perturbed:
        if pd.api.types.is_numeric_dtype(perturbed[column]):
            continue
        counts = perturbed[column].value_counts(dropna=False)
        rare = set(counts.loc[counts < minimum_count].index)
        if rare:
            perturbed[column] = perturbed[column].where(~perturbed[column].isin(rare), "Other")
    return perturbed


@audited("MODEL_SENSITIVITY", "validation_features", "sensitivity_results")
def run_sensitivity(
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
) -> dict[str, Any]:
    """Measure validation robustness; never loads or rewrites the held-out test."""
    context = load_explanation_context()
    model = context["model"]
    features = context["features"]
    labels = context["labels"]
    validation_features = features.iloc[context["validation_indices"]]
    validation_labels = labels.iloc[context["validation_indices"]].to_numpy(dtype=int)
    threshold = context["threshold"]
    baseline_probabilities = model.predict_proba(validation_features)[:, 1]
    baseline_predictions = (baseline_probabilities >= threshold).astype(int)
    baseline_auc = float(roc_auc_score(validation_labels, baseline_probabilities))
    baseline_recall = float(recall_score(validation_labels, baseline_predictions))
    baseline_mean_risk = float(np.mean(baseline_probabilities))

    rows: list[dict[str, Any]] = []

    def add_row(
        perturbation: str,
        perturbation_value: str,
        seed: int,
        perturbed: pd.DataFrame,
    ) -> None:
        probabilities = model.predict_proba(perturbed)[:, 1]
        predictions = (probabilities >= threshold).astype(int)
        rows.append(
            {
                "perturbation": perturbation,
                "perturbation_value": perturbation_value,
                "seed": seed,
                "roc_auc": float(roc_auc_score(validation_labels, probabilities)),
                "pr_auc": float(average_precision_score(validation_labels, probabilities)),
                "recall": float(recall_score(validation_labels, predictions)),
                "mean_predicted_risk": float(np.mean(probabilities)),
                "mean_risk_change": float(
                    np.mean(probabilities) - baseline_mean_risk
                ),
                "roc_auc_change": float(
                    roc_auc_score(validation_labels, probabilities) - baseline_auc
                ),
                "recall_change": float(
                    recall_score(validation_labels, predictions) - baseline_recall
                ),
            }
        )

    for seed in seeds:
        for fraction in (0.05, 0.10):
            add_row(
                "numeric_relative",
                f"+/-{int(fraction * 100)}%",
                seed,
                perturb_numeric(validation_features, fraction, seed),
            )
        for fraction in (0.025, 0.05, 0.10):
            add_row(
                "gaussian_noise",
                f"sd={fraction}",
                seed,
                perturb_numeric(validation_features, fraction, seed, gaussian=True),
            )
        for missing_fraction in (0.05, 0.10, 0.20):
            add_row(
                "missingify",
                f"{int(missing_fraction * 100)}%",
                seed,
                missingify(validation_features, missing_fraction, seed),
            )
        add_row(
            "rare_category_to_other",
            "minimum_count=100",
            seed,
            swap_rare_categories(validation_features, minimum_count=100),
        )

    sensitivity_frame = pd.DataFrame(rows)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = METRICS_DIR / "sensitivity_results.csv"
    sensitivity_frame.to_csv(csv_path, index=False)

    summary = (
        sensitivity_frame.groupby("perturbation", as_index=False)
        .agg(
            auc_change_mean=("roc_auc_change", "mean"),
            auc_change_std=("roc_auc_change", "std"),
            recall_change_mean=("recall_change", "mean"),
            recall_change_std=("recall_change", "std"),
            mean_risk_change_mean=("mean_risk_change", "mean"),
        )
        .sort_values("auc_change_mean")
    )
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.barh(
        summary["perturbation"],
        summary["auc_change_mean"],
        xerr=summary["auc_change_std"].fillna(0),
        color="#4472C4",
    )
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel("Mean change in validation ROC-AUC")
    axis.set_title("Model robustness across perturbations")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "robustness.png", dpi=150)
    plt.close(figure)

    report = {
        "evaluation_partition": "validation",
        "test_partition_used": False,
        "seed_list": list(seeds),
        "baseline": {
            "roc_auc": baseline_auc,
            "recall": baseline_recall,
            "mean_predicted_risk": baseline_mean_risk,
        },
        "perturbation_summary": summary.to_dict(orient="records"),
        "row_count": int(len(sensitivity_frame)),
        "patient_level_rows_written": False,
    }
    (METRICS_DIR / "sensitivity_summary.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    import logging

    logging.getLogger(__name__).info(
        "Sensitivity summary: %s",
        json.dumps(run_sensitivity(), indent=2),
    )
