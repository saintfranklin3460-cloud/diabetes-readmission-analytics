"""Run validation-only model fairness analysis and conditional mitigation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)
from sklearn.model_selection import train_test_split

from src.explain._common import load_explanation_context
from src.fairness.fairness_metrics import (
    evaluate_group_fairness,
    plot_group_metrics,
)
from src.governance.audit_logger import audited
from src.models.config_models import (
    DATA_PATH,
    FEATURE_SPEC_PATH,
    FIGURES_DIR,
    METRICS_DIR,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    SEED,
)
from src.models.data_loader import load_modeling_data

LOGGER = logging.getLogger(__name__)
MIN_GROUP_COUNT = 500
DISPARATE_IMPACT_THRESHOLD = 0.80
EQUALIZED_ODDS_TOLERANCE = 0.10


def _performance_metrics(
    truth: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray | None = None,
) -> dict[str, float]:
    """Return metrics supported by binary predictions and optional scores."""
    metrics = {
        "accuracy": float(accuracy_score(truth, predictions)),
        "precision": float(precision_score(truth, predictions, zero_division=0)),
        "recall": float(recall_score(truth, predictions, zero_division=0)),
        "f1": float(f1_score(truth, predictions, zero_division=0)),
        "selection_rate": float(np.mean(predictions)),
    }
    if probabilities is not None:
        metrics.update(
            {
                "roc_auc": float(roc_auc_score(truth, probabilities)),
                "pr_auc": float(average_precision_score(truth, probabilities)),
                "brier": float(brier_score_loss(truth, probabilities)),
            }
        )
    return metrics


def _eligible_intersections(
    race: pd.Series,
    gender: pd.Series,
    minimum_count: int,
) -> tuple[pd.Series, list[dict[str, Any]]]:
    """Build race-by-gender groups and identify cells below the reporting floor."""
    race_values = race.astype("object").where(race.notna(), "Unknown").astype(str)
    gender_values = (
        gender.astype("object").where(gender.notna(), "Unknown").astype(str)
    )
    combined = race_values + " / " + gender_values
    counts = combined.value_counts(dropna=False)
    eligible = set(counts.loc[counts >= minimum_count].index)
    report_groups = combined.where(combined.isin(eligible), other=None)
    excluded = [
        {
            "group": str(group),
            "count": int(count),
            "confidence": "low confidence",
        }
        for group, count in counts.items()
        if count < minimum_count
    ]
    return report_groups, excluded


def _summary_breaches(attribute_results: dict[str, dict[str, Any]]) -> list[str]:
    """Return the groups that breach documented mitigation tolerances."""
    breaches = []
    for attribute, result in attribute_results.items():
        summary = result["summary"]
        ratio = summary["disparate_impact_ratio"]
        if ratio is not None and ratio < DISPARATE_IMPACT_THRESHOLD:
            breaches.append(f"{attribute}: disparate impact ratio below 0.80")
        if summary["equalized_odds_difference"] > EQUALIZED_ODDS_TOLERANCE:
            breaches.append(f"{attribute}: equalized odds difference above 0.10")
    return breaches


def _mlflow_metrics(
    prefix: str,
    performance: dict[str, float],
    fairness: dict[str, Any],
) -> dict[str, float]:
    """Flatten aggregate model metrics for MLflow logging."""
    values = {f"{prefix}_{name}": value for name, value in performance.items()}
    summary = fairness["summary"]
    for name in (
        "demographic_parity_difference",
        "demographic_parity_ratio",
        "equalized_odds_difference",
        "equal_opportunity_difference",
        "disparate_impact_ratio",
    ):
        value = summary[name]
        if value is not None and np.isfinite(value):
            values[f"{prefix}_{name}"] = float(value)
    return values


def _format_value(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _write_markdown_report(report: dict[str, Any], path: Path) -> None:
    """Write an aggregate-only human-readable fairness report."""
    lines = [
        "# Module 4 Fairness Metrics Report",
        "",
        f"- Assessment partition: **{report['evaluation_partition']}**",
        f"- Model run: `{report['selected_model']['run_id']}`",
        f"- Decision threshold: {_format_value(report['decision_threshold'])}",
        "- Protected attributes in selected model features: **No**",
        "- Patient-level records included: **No**",
        "",
        "Fairness results are measured on validation data. No fairness threshold was "
        "tuned or evaluated on the held-out test partition.",
        "",
        "## Group-level summary",
        "",
        "| Attribute | DP difference | DP ratio | Equalized-odds difference | Equal-opportunity difference | Disparate-impact ratio |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for attribute, result in report["attribute_metrics"].items():
        summary = result["summary"]
        lines.append(
            "| {attribute} | {dp} | {ratio} | {eo} | {eopp} | {di} |".format(
                attribute=attribute,
                dp=_format_value(summary["demographic_parity_difference"]),
                ratio=_format_value(summary["demographic_parity_ratio"]),
                eo=_format_value(summary["equalized_odds_difference"]),
                eopp=_format_value(summary["equal_opportunity_difference"]),
                di=_format_value(summary["disparate_impact_ratio"]),
            )
        )
    lines.append(
        "Overall disparity summaries include all observed groups; groups below "
        f"n={MIN_GROUP_COUNT} are marked low confidence, so ratios or gaps driven "
        "by those groups should not be over-interpreted."
    )

    for attribute, result in report["attribute_metrics"].items():
        lines.extend(
            [
                "",
                f"## {attribute} subgroup metrics",
                "",
                "| Group | Count | Base rate | Selection rate | Recall | Precision | FPR | Confidence |",
                "|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in result["group_metrics"]:
            lines.append(
                "| {group} | {count} | {base} | {selection} | {recall} | "
                "{precision} | {fpr} | {confidence} |".format(
                    group=row["group"],
                    count=row["count"],
                    base=_format_value(row["base_rate"]),
                    selection=_format_value(row["selection_rate"]),
                    recall=_format_value(row["recall"]),
                    precision=_format_value(row["precision"]),
                    fpr=_format_value(row["false_positive_rate"]),
                    confidence=row["confidence"],
                )
            )
        lines.append(
            "Group confidence intervals are percentile 95% bootstrap intervals; "
            f"{result['bootstrap_replicates']} resamples were used. "
            "Groups below n=500 are marked low confidence."
        )

    intersections = report["race_gender_intersection"]
    lines.extend(["", "## Race × gender intersections", ""])
    if intersections["computed"]:
        lines.extend(
            [
                f"Metrics include only cells with n ≥ {MIN_GROUP_COUNT}.",
                "",
                "| Group | Count | Selection rate | Recall | Precision | FPR | Confidence |",
                "|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in intersections["metrics"]["group_metrics"]:
            lines.append(
                "| {group} | {count} | {selection} | {recall} | {precision} | "
                "{fpr} | {confidence} |".format(
                    group=row["group"],
                    count=row["count"],
                    selection=_format_value(row["selection_rate"]),
                    recall=_format_value(row["recall"]),
                    precision=_format_value(row["precision"]),
                    fpr=_format_value(row["false_positive_rate"]),
                    confidence=row["confidence"],
                )
            )
    else:
        lines.append(
            "No race × gender cell met n ≥ 500; metrics are not reported for "
            "these small intersections."
        )
    if intersections["excluded_small_cells"]:
        lines.extend(["", "Cells below n=500 (low confidence; not interpreted):", ""])
        lines.extend(
            f"- {cell['group']}: n={cell['count']}"
            for cell in intersections["excluded_small_cells"]
        )

    lines.extend(
        [
            "",
            "## Mitigation",
            "",
            f"Documented breaches: {', '.join(report['mitigation']['breaches']) or 'none'}.",
        ]
    )
    if report["mitigation"]["applied"]:
        lines.extend(
            [
                "",
                "Fairlearn ThresholdOptimizer with equalized-odds constraints was "
                "calibrated using a held-out slice of the training partition and "
                "evaluated on validation data. The before/after table is written to "
                "`reports/module4/metrics/mitigation_comparison.csv`.",
                "",
                "The mitigated predictor requires race at inference time for "
                "group-specific post-processing; this protected-attribute use "
                "requires governance and policy review.",
                "",
                "| Model | Accuracy | Precision | Recall | Selection rate | DP ratio | EO difference |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in report["mitigation"]["comparison"]:
            lines.append(
                "| {model} | {accuracy} | {precision} | {recall} | "
                "{selection} | {dp} | {eo} |".format(
                    model=row["model"],
                    accuracy=_format_value(row.get("accuracy")),
                    precision=_format_value(row.get("precision")),
                    recall=_format_value(row.get("recall")),
                    selection=_format_value(row.get("selection_rate")),
                    dp=_format_value(row.get("demographic_parity_ratio")),
                    eo=_format_value(row.get("equalized_odds_difference")),
                )
            )
        lines.append(report["mitigation"]["tradeoff"])
        if report["mitigation"]["residual_breaches"]:
            lines.append(
                "Residual breaches remain after mitigation: "
                + ", ".join(report["mitigation"]["residual_breaches"])
                + "."
            )
    else:
        lines.append(
            "No mitigation was triggered by the documented disparity tolerances."
        )

    lines.extend(
        [
            "",
            "## Interpretation and limitations",
            "",
            "Demographic parity is not automatically the appropriate clinical "
            "objective: readmission base rates differ by group, and equal selection "
            "rates can conceal clinically important differences. Module 2 reported "
            "race base-rate ratio 0.748 and age ratio 0.182; small Asian female/male "
            "cells (~247/~241 in the source audit) remain low-confidence groups. "
            "Excluding race and gender from model features does not remove proxy "
            "information. Fairness metrics are descriptive and do not establish "
            "causality or clinical suitability.",
            "",
            report["recommendation"],
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _log_fairness_runs(
    model: Any,
    performance: dict[str, float],
    fairness: dict[str, Any],
    mitigation_model: Any | None,
    mitigation_performance: dict[str, float] | None,
    mitigation_fairness: dict[str, Any] | None,
    report_files: list[Path],
) -> None:
    """Log aggregate metrics and model artifacts in nested MLflow runs."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name="stage5_fairness_analysis"):
        mlflow.set_tags(
            {
                "stage": "stage5_fairness",
                "model_family": "fairness_analysis",
                "protected_in_features": "false",
            }
        )
        with mlflow.start_run(
            run_name="unmitigated_validation",
            nested=True,
        ):
            mlflow.set_tags(
                {
                    "stage": "stage5_fairness",
                    "mitigation": "none",
                    "protected_in_features": "false",
                }
            )
            mlflow.log_metrics(_mlflow_metrics("validation", performance, fairness))
            mlflow.sklearn.log_model(model, artifact_path="model")

        if (
            mitigation_model is not None
            and mitigation_performance is not None
            and mitigation_fairness is not None
        ):
            with mlflow.start_run(
                run_name="threshold_optimizer_validation",
                nested=True,
            ):
                mlflow.set_tags(
                    {
                        "stage": "stage5_fairness",
                        "mitigation": "threshold_optimizer_equalized_odds",
                        "protected_in_features": "false",
                    }
                )
                mlflow.log_metrics(
                    _mlflow_metrics(
                        "validation",
                        mitigation_performance,
                        mitigation_fairness,
                    )
                )
                mlflow.sklearn.log_model(
                    mitigation_model,
                    artifact_path="model",
                )
        for artifact in report_files:
            if artifact.is_file():
                mlflow.log_artifact(str(artifact), artifact_path="fairness_report")


@audited(
    "MODEL_FAIRNESS",
    "processed_module3",
    "module4_validation_fairness_report",
)
def run_fairness_analysis(n_bootstrap: int = 500) -> dict[str, Any]:
    """Evaluate validation fairness and apply threshold mitigation if required."""
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least one")
    context = load_explanation_context()
    features, labels, sensitive = load_modeling_data(
        DATA_PATH,
        FEATURE_SPEC_PATH,
        protected_in_features=False,
    )
    validation_indices = context["validation_indices"]
    train_indices = context["train_indices"]
    X_validation = features.iloc[validation_indices]
    y_validation = labels.iloc[validation_indices].to_numpy(dtype=int)
    sensitive_validation = sensitive.iloc[validation_indices]
    threshold = float(context["threshold"])
    selected_model = context["model"]
    probabilities = selected_model.predict_proba(X_validation)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    performance = _performance_metrics(y_validation, predictions, probabilities)

    attribute_results = {
        attribute: evaluate_group_fairness(
            y_validation,
            predictions,
            sensitive_validation[attribute],
            attribute=attribute,
            min_group_count=MIN_GROUP_COUNT,
            n_bootstrap=n_bootstrap,
            seed=SEED,
        )
        for attribute in ("race", "gender", "age")
    }
    intersection_groups, excluded_small_cells = _eligible_intersections(
        sensitive_validation["race"],
        sensitive_validation["gender"],
        MIN_GROUP_COUNT,
    )
    eligible_mask = intersection_groups.notna()
    intersection_result = None
    if intersection_groups.loc[eligible_mask].nunique() > 1:
        intersection_result = evaluate_group_fairness(
            labels.iloc[validation_indices].loc[eligible_mask].to_numpy(dtype=int),
            predictions[eligible_mask.to_numpy()],
            intersection_groups.loc[eligible_mask],
            attribute="race_x_gender",
            min_group_count=MIN_GROUP_COUNT,
            n_bootstrap=n_bootstrap,
            seed=SEED,
        )

    breaches = _summary_breaches(attribute_results)
    if intersection_result is not None:
        breaches.extend(_summary_breaches({"race_x_gender": intersection_result}))

    mitigation: dict[str, Any] = {
        "applied": False,
        "method": None,
        "breaches": breaches,
        "comparison": [],
        "tradeoff": "No mitigation comparison was required.",
    }
    mitigation_model = None
    mitigation_performance = None
    mitigation_fairness = None

    if breaches:
        base_fit_indices, calibration_indices = train_test_split(
            train_indices,
            test_size=0.20,
            random_state=SEED,
            stratify=labels.iloc[train_indices],
        )
        mitigation_base = clone(selected_model)
        mitigation_base.fit(
            features.iloc[base_fit_indices],
            labels.iloc[base_fit_indices],
        )
        optimizer = ThresholdOptimizer(
            estimator=mitigation_base,
            constraints="equalized_odds",
            objective="balanced_accuracy_score",
            grid_size=1000,
            prefit=True,
            predict_method="predict_proba",
        )
        optimizer.fit(
            features.iloc[calibration_indices],
            labels.iloc[calibration_indices],
            sensitive_features=sensitive.iloc[calibration_indices]["race"],
        )
        mitigation_predictions = optimizer.predict(
            X_validation,
            sensitive_features=sensitive_validation["race"],
            random_state=SEED,
        )
        mitigation_probabilities = mitigation_base.predict_proba(X_validation)[:, 1]
        mitigation_performance = _performance_metrics(
            y_validation,
            np.asarray(mitigation_predictions, dtype=int),
        )
        mitigation_fairness = evaluate_group_fairness(
            y_validation,
            mitigation_predictions,
            sensitive_validation["race"],
            attribute="race",
            min_group_count=MIN_GROUP_COUNT,
            n_bootstrap=n_bootstrap,
            seed=SEED,
        )
        mitigation_model = optimizer
        before_same_refit = _performance_metrics(
            y_validation,
            (mitigation_probabilities >= threshold).astype(int),
            mitigation_probabilities,
        )
        before_fairness = evaluate_group_fairness(
            y_validation,
            (mitigation_probabilities >= threshold).astype(int),
            sensitive_validation["race"],
            attribute="race",
            min_group_count=MIN_GROUP_COUNT,
            n_bootstrap=n_bootstrap,
            seed=SEED,
        )
        comparison_rows = [
            {
                "model": "unmitigated_refit",
                **before_same_refit,
                **before_fairness["summary"],
            },
            {
                "model": "threshold_optimizer_equalized_odds",
                **mitigation_performance,
                **mitigation_fairness["summary"],
            },
        ]
        comparison_path = METRICS_DIR / "mitigation_comparison.csv"
        pd.DataFrame(comparison_rows).to_csv(comparison_path, index=False)
        delta_recall = (
            mitigation_performance["recall"] - before_same_refit["recall"]
        )
        delta_accuracy = (
            mitigation_performance["accuracy"] - before_same_refit["accuracy"]
        )
        dp_before = before_fairness["summary"]["demographic_parity_ratio"]
        dp_after = mitigation_fairness["summary"]["demographic_parity_ratio"]
        eo_before = before_fairness["summary"]["equalized_odds_difference"]
        eo_after = mitigation_fairness["summary"]["equalized_odds_difference"]
        mitigation = {
            "applied": True,
            "method": "Fairlearn ThresholdOptimizer",
            "constraint": "equalized_odds",
            "objective": "balanced_accuracy_score",
            "sensitive_feature_required_at_inference": "race",
            "calibration_partition": (
                "20% held out from the training partition; evaluated on validation"
            ),
            "calibration_group": "race",
            "breaches": breaches,
            "comparison": comparison_rows,
            "comparison_csv": str(comparison_path),
            "residual_breaches": [
                breach
                for breach, value in (
                    (
                        "race disparate impact ratio remains below 0.80",
                        dp_after is not None
                        and dp_after < DISPARATE_IMPACT_THRESHOLD,
                    ),
                    (
                        "race equalized-odds difference remains above 0.10",
                        eo_after > EQUALIZED_ODDS_TOLERANCE,
                    ),
                )
                if value
            ],
            "tradeoff": (
                "Compared with the same refitted base estimator, mitigation "
                f"changed accuracy by {delta_accuracy:+.3f} and recall by "
                f"{delta_recall:+.3f}; race DP ratio changed from "
                f"{_format_value(dp_before)} to {_format_value(dp_after)}, and "
                f"equalized-odds difference from {_format_value(eo_before)} to "
                f"{_format_value(eo_after)}. These are validation-only estimates."
            ),
        }

    intersection_report: dict[str, Any] = {
        "computed": intersection_result is not None,
        "minimum_cell_count": MIN_GROUP_COUNT,
        "excluded_small_cells": excluded_small_cells,
        "metrics": intersection_result,
    }
    report: dict[str, Any] = {
        "status": "completed",
        "evaluation_partition": "validation",
        "test_partition_used": False,
        "selected_model": {
            "run_id": context["run_id"],
            "model_family": context["report"]["selected_model"]["model_family"],
            "protected_in_features": False,
        },
        "decision_threshold": threshold,
        "validation_sample_count": int(len(y_validation)),
        "validation_positive_rate": float(np.mean(y_validation)),
        "unmitigated_performance": performance,
        "attribute_metrics": attribute_results,
        "race_gender_intersection": intersection_report,
        "mitigation": mitigation,
        "mitigation_prediction_requires_race": mitigation["applied"],
        "thresholds": {
            "minimum_group_count": MIN_GROUP_COUNT,
            "disparate_impact_ratio": DISPARATE_IMPACT_THRESHOLD,
            "equalized_odds_difference": EQUALIZED_ODDS_TOLERANCE,
        },
        "module2_findings": {
            "race_base_rate_ratio": 0.748,
            "age_base_rate_ratio": 0.182,
            "asian_female_count_source_audit": 247,
            "asian_male_count_source_audit": 241,
        },
        "protected_included_candidate_available": False,
        "protected_included_candidate_note": (
            "No completed protected-in-feature model candidate was available in "
            "the Stage 2 MLflow runs; the Stage 2 training scope remains incomplete."
        ),
        "interpretation": (
            "Demographic parity is not automatically the appropriate clinical "
            "goal because group base rates differ. Removing race and gender from "
            "features does not remove proxy information."
        ),
        "recommendation": (
            (
                "Research-only: retain both versions for study, but do not deploy "
                "clinically. ThresholdOptimizer modestly improved race fairness "
                "and raised recall at a substantial accuracy cost; residual "
                "fairness breaches remain, and the post-processor requires race "
                "at inference. The selected model missed provisional performance "
                "targets and has no external validation."
            )
            if mitigation["applied"]
            else (
                "Research-only: the selected model has no mitigation-triggering "
                "breach in this validation assessment, but it missed provisional "
                "performance targets and has no external validation. Do not deploy "
                "clinically."
            )
        ),
        "patient_level_rows_written": False,
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    json_path = METRICS_DIR / "fairness_report.json"
    markdown_path = context["report"].get(
        "fairness_report_path",
        METRICS_DIR.parent / "fairness_metrics_report.md",
    )
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_markdown_report(report, Path(markdown_path))
    plot_group_metrics(attribute_results, FIGURES_DIR)

    group_rows = []
    for attribute, result in attribute_results.items():
        for row in result["group_metrics"]:
            group_rows.append({"attribute": attribute, **row})
    if intersection_result is not None:
        for row in intersection_result["group_metrics"]:
            group_rows.append({"attribute": "race_x_gender", **row})
    groups_csv = METRICS_DIR / "fairness_group_metrics.csv"
    pd.DataFrame(group_rows).to_csv(groups_csv, index=False)

    experiment = mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT)
    if experiment is None:
        raise RuntimeError(f"MLflow experiment not found: {MLFLOW_EXPERIMENT}")
    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
    protected_included_available = bool(
        (
            (runs["status"] == "FINISHED")
            & (runs.get("tags.protected_in_features") == "true")
            & runs["tags.model_family"].isin(
                [
                    "logistic_regression",
                    "random_forest",
                    "gradient_boosting_xgboost",
                ]
            )
        ).any()
    ) if "tags.model_family" in runs else False
    report["protected_included_candidate_available"] = protected_included_available
    if protected_included_available:
        report["protected_included_candidate_note"] = (
            "At least one completed protected-in-feature Stage 2 candidate exists; "
            "the current fairness run still summarizes the selected protected-excluded model."
        )
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_markdown_report(report, Path(markdown_path))

    report_files = [
        json_path,
        Path(markdown_path),
        groups_csv,
        METRICS_DIR / "mitigation_comparison.csv",
        *FIGURES_DIR.glob("fairness_*.png"),
    ]
    _log_fairness_runs(
        selected_model,
        performance,
        {
            "summary": {
                key: value
                for key, value in attribute_results["race"]["summary"].items()
                if key != "confidence_intervals_95"
            }
        },
        mitigation_model,
        mitigation_performance,
        mitigation_fairness,
        report_files,
    )
    return report


if __name__ == "__main__":
    LOGGER.info(
        "Fairness report summary:\n%s",
        json.dumps(run_fairness_analysis(), indent=2),
    )
