"""Select validation thresholds and evaluate the chosen model on the test set."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
)

from src.governance.audit_logger import audited
from src.models.config_models import (
    BETA,
    DATA_PATH,
    FEATURE_SPEC_PATH,
    FIGURES_DIR,
    METRICS_DIR,
    MIN_PRECISION,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    SEED,
)
from src.models.data_loader import load_modeling_data
from src.models.split import make_split

logger = logging.getLogger(__name__)


def calculate_metrics(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Calculate thresholded classification and probability metrics."""
    truth = np.asarray(y_true, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    if truth.ndim != 1 or scores.ndim != 1 or truth.shape != scores.shape:
        raise ValueError("Labels and probabilities must be matching one-dimensional arrays")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Probabilities must be finite values between zero and one")
    if np.unique(truth).size != 2:
        raise ValueError("Both classes must be present to calculate evaluation metrics")

    predictions = scores >= threshold
    return {
        "accuracy": float(accuracy_score(truth, predictions)),
        "precision": float(precision_score(truth, predictions, zero_division=0)),
        "recall": float(recall_score(truth, predictions, zero_division=0)),
        "f1": float(f1_score(truth, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, scores)),
        "pr_auc": float(average_precision_score(truth, scores)),
        "brier": float(brier_score_loss(truth, scores)),
    }


def select_threshold(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    beta: float = BETA,
    min_precision: float = MIN_PRECISION,
    recall_target: float = 0.70,
) -> dict[str, Any]:
    """Choose a validation threshold by F-beta subject to minimum precision."""
    truth = np.asarray(y_true, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    if truth.ndim != 1 or scores.ndim != 1 or truth.shape != scores.shape:
        raise ValueError("Labels and probabilities must be matching one-dimensional arrays")
    if np.unique(truth).size != 2:
        raise ValueError("Both classes must be present to select a threshold")
    if beta <= 0 or not 0 <= min_precision <= 1 or not 0 <= recall_target <= 1:
        raise ValueError("beta must be positive and precision/recall targets must be in [0, 1]")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Probabilities must be finite values between zero and one")

    precision, recall, thresholds = precision_recall_curve(truth, scores)
    threshold_precision = precision[:-1]
    threshold_recall = recall[:-1]
    beta_squared = beta**2
    denominator = beta_squared * threshold_precision + threshold_recall
    f_beta = np.divide(
        (1 + beta_squared) * threshold_precision * threshold_recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0,
    )
    eligible = np.flatnonzero(threshold_precision >= min_precision)
    precision_constraint_met = bool(len(eligible))
    candidates = eligible if precision_constraint_met else np.arange(len(thresholds))
    if not len(candidates):
        raise ValueError("No probability thresholds are available")

    best_index = max(
        candidates,
        key=lambda index: (
            f_beta[index],
            threshold_precision[index],
            thresholds[index],
        ),
    )
    chosen_threshold = float(thresholds[best_index])
    chosen_predictions = scores >= chosen_threshold
    flagged_count = int(chosen_predictions.sum())

    recall_candidates = np.flatnonzero(threshold_recall >= recall_target)
    recall_threshold: dict[str, Any] | None = None
    if len(recall_candidates):
        recall_index = int(recall_candidates[-1])
        target_threshold = float(thresholds[recall_index])
        target_predictions = scores >= target_threshold
        recall_threshold = {
            "threshold": target_threshold,
            "precision": float(threshold_precision[recall_index]),
            "recall": float(threshold_recall[recall_index]),
            "flagged_count": int(target_predictions.sum()),
            "flagged_per_100": float(target_predictions.mean() * 100),
        }

    return {
        "threshold": chosen_threshold,
        "beta": float(beta),
        "minimum_precision": float(min_precision),
        "precision_constraint_met": precision_constraint_met,
        "fallback_used": not precision_constraint_met,
        "precision": float(threshold_precision[best_index]),
        "recall": float(threshold_recall[best_index]),
        "f_beta": float(f_beta[best_index]),
        "flagged_count": flagged_count,
        "flagged_per_100": float(chosen_predictions.mean() * 100),
        "recall_target": float(recall_target),
        "recall_target_threshold": recall_threshold,
    }


def bootstrap_confidence_intervals(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    n_bootstrap: int = 1000,
    seed: int = SEED,
) -> dict[str, dict[str, float | int]]:
    """Estimate percentile 95% bootstrap intervals for held-out test metrics."""
    truth = np.asarray(y_true, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    if truth.ndim != 1 or scores.ndim != 1 or truth.shape != scores.shape:
        raise ValueError("Labels and probabilities must be matching one-dimensional arrays")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least one")
    if np.unique(truth).size != 2:
        raise ValueError("Both classes must be present to bootstrap evaluation metrics")

    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {
        name: []
        for name in (
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
            "brier",
        )
    }
    for _ in range(n_bootstrap):
        indices = rng.integers(0, len(truth), size=len(truth))
        sample_truth = truth[indices]
        sample_scores = scores[indices]
        if np.unique(sample_truth).size != 2:
            continue
        sample_metrics = calculate_metrics(sample_truth, sample_scores, threshold)
        for name, value in sample_metrics.items():
            values[name].append(value)

    intervals: dict[str, dict[str, float | int]] = {}
    for name, samples in values.items():
        if not samples:
            raise RuntimeError(f"No valid bootstrap samples for metric {name}")
        lower, upper = np.percentile(samples, [2.5, 97.5])
        intervals[name] = {
            "lower": float(lower),
            "upper": float(upper),
            "valid_replicates": len(samples),
        }
    return intervals


def _choose_completed_run(runs: pd.DataFrame) -> pd.Series:
    """Choose the highest validation PR-AUC among completed model parent runs."""
    candidates = runs.loc[
        (runs["status"] == "FINISHED")
        & runs["tags.model_family"].isin(
            ["logistic_regression", "random_forest", "gradient_boosting_xgboost"]
        )
        & (runs["tags.protected_in_features"] == "false")
        & runs["metrics.pr_auc"].notna()
        & runs["tags.stage"].isin(["tuning", "stage2_refinement"])
        & runs["tags.imbalance_method"].isin(
            ["class_weight", "smote", "scale_pos_weight"]
        )
    ]
    if candidates.empty:
        raise RuntimeError("No completed validation-scored model runs are available")
    return candidates.sort_values(
        ["metrics.pr_auc", "start_time"],
        ascending=[False, False],
    ).iloc[0]


def _save_figures(
    y_true: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
    comparison: pd.DataFrame,
) -> None:
    """Save aggregate test evaluation and comparison figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    predictions = (probabilities >= threshold).astype(int)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        predictions,
        labels=[0, 1],
        ax=ax,
        colorbar=False,
    )
    ax.set_title(f"Test confusion matrix (threshold={threshold:.3f})")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_true, probabilities, ax=ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curve.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    ax.plot(recall, precision)
    ax.set(
        xlabel="Recall",
        ylabel="Precision",
        title="Test precision-recall curve",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "precision_recall_curve.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    CalibrationDisplay.from_predictions(
        y_true,
        probabilities,
        n_bins=10,
        strategy="quantile",
        ax=ax,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "calibration_curve.png", dpi=150)
    plt.close(fig)

    metrics_to_plot = ["pr_auc", "roc_auc"]
    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(10, 4))
    for ax, metric in zip(axes, metrics_to_plot):
        ax.bar(comparison["model"], comparison[metric], color="#4472C4")
        ax.set_title(metric.replace("_", " ").upper())
        ax.tick_params(axis="x", labelrotation=25)
        ax.set_ylim(0, min(1.0, max(0.2, float(comparison[metric].max()) * 1.15)))
    fig.suptitle("Test-set model comparison")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)


@audited("MODEL_EVALUATE", "processed_module3", "module4_test_evaluation")
def run_evaluation(
    run_id: str | None = None,
    n_bootstrap: int = 1000,
) -> dict[str, Any]:
    """Select by validation PR-AUC, then evaluate the selected run on test once."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = METRICS_DIR / "final_evaluation.json"
    if output_path.exists():
        raise RuntimeError(
            "Final test evaluation already exists; refusing to touch the test set again"
        )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    experiment = mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT)
    if experiment is None:
        raise RuntimeError(f"MLflow experiment not found: {MLFLOW_EXPERIMENT}")
    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
    selected = (
        runs.loc[runs["run_id"] == run_id].iloc[0]
        if run_id is not None
        else _choose_completed_run(runs)
    )
    if selected["status"] != "FINISHED" or pd.isna(selected["metrics.pr_auc"]):
        raise ValueError(f"Run {selected['run_id']} is not a completed validation-scored run")
    if selected["tags.protected_in_features"] != "false":
        raise ValueError("Stage 3 requires selecting a model without race/gender features")

    X, y, _ = load_modeling_data(DATA_PATH, FEATURE_SPEC_PATH, protected_in_features=False)
    train_idx, validation_idx, test_idx, _ = make_split(X, y)
    model_uri = f"runs:/{selected['run_id']}/model"
    model = mlflow.sklearn.load_model(model_uri)

    validation_probabilities = model.predict_proba(X.iloc[validation_idx])[:, 1]
    threshold = select_threshold(y.iloc[validation_idx], validation_probabilities)

    output_path.write_text(
        json.dumps(
            {
                "status": "in_progress",
                "selected_run_id": selected["run_id"],
                "started_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    test_features = X.iloc[test_idx]
    test_labels = y.iloc[test_idx]
    test_probabilities = model.predict_proba(test_features)[:, 1]
    test_metrics = calculate_metrics(
        test_labels,
        test_probabilities,
        threshold["threshold"],
    )
    confidence_intervals = bootstrap_confidence_intervals(
        test_labels,
        test_probabilities,
        threshold["threshold"],
        n_bootstrap=n_bootstrap,
    )

    baseline_results: list[dict[str, Any]] = []
    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    for strategy in ("most_frequent", "stratified"):
        baseline = DummyClassifier(strategy=strategy, random_state=SEED)
        baseline.fit(X_train, y_train)
        baseline_probabilities = baseline.predict_proba(test_features)[:, 1]
        baseline_results.append(
            {
                "model": f"dummy_{strategy}",
                "model_family": "DummyClassifier",
                "run_id": "",
                "threshold": 0.5,
                **calculate_metrics(test_labels, baseline_probabilities, 0.5),
            }
        )
    selected_result = {
        "model": (
            f"{selected['tags.model_family']}_{selected['tags.imbalance_method']}"
        ),
        "protected_in_features": False,
        "imbalance_method": selected["tags.imbalance_method"],
        "model_family": selected["tags.model_family"],
        "run_id": selected["run_id"],
        "threshold": threshold["threshold"],
        **test_metrics,
    }
    selected_validation_result = {
        "model": (
            f"{selected['tags.model_family']}_{selected['tags.imbalance_method']}"
        ),
        "protected_in_features": False,
        "imbalance_method": selected["tags.imbalance_method"],
        "model_family": selected["tags.model_family"],
        "run_id": selected["run_id"],
        "threshold": 0.5,
        "accuracy": float(selected["metrics.accuracy"]),
        "precision": float(selected["metrics.precision"]),
        "recall": float(selected["metrics.recall"]),
        "f1": float(selected["metrics.f1"]),
        "roc_auc": float(selected["metrics.roc_auc"]),
        "pr_auc": float(selected["metrics.pr_auc"]),
        "brier": float(selected["metrics.brier"]),
        "evaluation_split": "validation",
    }
    test_comparison = pd.DataFrame([*baseline_results, selected_result])
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    comparison_path = METRICS_DIR / "model_comparison.csv"
    if comparison_path.exists():
        existing_comparison = pd.read_csv(comparison_path)
        if "evaluation_split" not in existing_comparison:
            existing_comparison["evaluation_split"] = "validation"
        if "run_id" in existing_comparison:
            existing_comparison = existing_comparison.loc[
                existing_comparison["run_id"] != selected["run_id"]
            ]
        existing_comparison = pd.concat(
            [existing_comparison, pd.DataFrame([selected_validation_result])],
            ignore_index=True,
            sort=False,
        )
        test_comparison["evaluation_split"] = "test"
        combined_comparison = pd.concat(
            [existing_comparison, test_comparison],
            ignore_index=True,
            sort=False,
        )
    else:
        test_comparison["evaluation_split"] = "test"
        combined_comparison = test_comparison
    combined_comparison.to_csv(comparison_path, index=False)
    _save_figures(
        test_labels,
        test_probabilities,
        threshold["threshold"],
        test_comparison,
    )

    report: dict[str, Any] = {
        "status": "completed",
        "evaluation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "selection_policy": "highest validation PR-AUC among completed, protected-excluded runs",
        "selected_model": {
            "run_id": selected["run_id"],
            "model_family": selected["tags.model_family"],
            "imbalance_method": selected["tags.imbalance_method"],
            "protected_in_features": False,
            "validation_pr_auc": float(selected["metrics.pr_auc"]),
            "validation_roc_auc": float(selected["metrics.roc_auc"]),
        },
        "threshold_selection": threshold,
        "test_metrics": test_metrics,
        "test_metric_confidence_intervals_95": confidence_intervals,
        "module2_targets": {
            "roc_auc_target": 0.75,
            "recall_target": 0.70,
            "roc_auc_met": test_metrics["roc_auc"] >= 0.75,
            "recall_at_selected_threshold_met": test_metrics["recall"] >= 0.70,
            "recall_target_workload": threshold["recall_target_threshold"],
        },
        "test_baselines": baseline_results,
        "test_sample_count": int(len(test_labels)),
        "positive_rate_test": float(test_labels.mean()),
        "stage2_scope_note": (
            "Only completed validation-scored runs were eligible. Random Forest, "
            "XGBoost, protected-included runs, and the interrupted SMOTE refinement "
            "were not available for this Stage 3 selection."
        ),
        "test_evaluated_once": True,
    }
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    logger.info("Stage 3 evaluation report:\n%s", json.dumps(run_evaluation(), indent=2))
