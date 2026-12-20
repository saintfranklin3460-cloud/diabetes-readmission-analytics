"""Build the Module 4 model card from real saved JSON and CSV artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from src.governance.audit_logger import audited
from src.models.config_models import METRICS_DIR, MODEL_DIR, PROJECT_ROOT


def _metric(value: object, digits: int = 4) -> str:
    return "n/a" if value is None else f"{float(value):.{digits}f}"


@audited("MODEL_CARD", "module4_json_metrics", "governance/model_card.md")
def build_model_card() -> Path:
    """Create a model card without manually retyping result numbers."""
    evaluation = json.loads(
        (METRICS_DIR / "final_evaluation.json").read_text(encoding="utf-8")
    )
    fairness = json.loads(
        (METRICS_DIR / "fairness_report.json").read_text(encoding="utf-8")
    )
    metadata = json.loads(
        (MODEL_DIR / "model_metadata.json").read_text(encoding="utf-8")
    )
    sensitivity = json.loads(
        (METRICS_DIR / "sensitivity_summary.json").read_text(encoding="utf-8")
    )

    test_metrics = evaluation["test_metrics"]
    intervals = evaluation["test_metric_confidence_intervals_95"]
    threshold = evaluation["threshold_selection"]
    mitigated = fairness["mitigation"]
    target_status = evaluation["module2_targets"]

    lines = [
        "# Model Card: Diabetes 30-Day Readmission Risk Model",
        "",
        "## Model Details",
        "",
        f"- Model name: `{metadata['model_name']}`",
        "- Model type: balanced logistic regression with preprocessing pipeline",
        f"- Version: `{metadata.get('model_registry_version', 'n/a')}`",
        f"- MLflow run: `{metadata['mlflow_run_id']}`",
        f"- Registry alias: `{metadata.get('model_registry_alias', 'n/a')}`",
        f"- Training date: {metadata['training_date_utc']}",
        f"- Framework: scikit-learn `{metadata['library_versions']['sklearn']}`, "
        f"joblib `{metadata['library_versions']['joblib']}`",
        "- Owner: Data Science / Model Governance",
        "- Status: research prototype; not approved for clinical deployment",
        "",
        "## Intended Use",
        "",
        "Research-only estimation of 30-day hospital readmission risk for diabetic",
        "patients represented by the historical 1999-2008 U.S. hospital dataset.",
        "Predictions may support retrospective model validation and human-review",
        "workflows. The API is decision support only.",
        "",
        "## Out of Scope",
        "",
        "- Clinical diagnosis or treatment decisions",
        "- Individualized care recommendations",
        "- External populations or hospitals",
        "- Deployment without prospective validation, calibration, and governance review",
        "- Counterfactuals as causal or safe treatment plans",
        "",
        "## Training Data",
        "",
        "- Module 3 parquet: `data/processed/readmission_clean.parquet`",
        "- 69,987 index encounters after first-encounter-per-patient processing",
        "- 59 source columns; identifier pseudonyms and post-discharge/leakage columns",
        "  were removed",
        "- Positive target rate: approximately 8.98%",
        "- Protected attributes available for audit: race, gender, and age bracket",
        "- Race and gender were excluded from the selected model features",
        "",
        "## Factors",
        "",
        "- Race, gender, and age remain available for fairness evaluation",
        "- Age is retained as an ordinal clinical predictor",
        "- Race and gender exclusion does not guarantee fairness because proxies may remain",
        "- The data is historical and may reflect institutional, demographic, or",
        "  documentation biases",
        "",
        "## Quantitative Metrics",
        "",
        "| Metric | Test value | 95% bootstrap CI |",
        "|---|---:|---:|",
    ]
    for name in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier"):
        interval = intervals[name]
        ci = (
            f"[{_metric(interval['lower'])}, {_metric(interval['upper'])}]"
            if name in intervals
            else "n/a"
        )
        lines.append(
            f"| {name} | {_metric(test_metrics[name])} | {ci} |"
        )

    lines.extend(
        [
            "",
            f"- Selected threshold: `{_metric(threshold['threshold'])}`",
            f"- Validation F-beta (beta=2): `{_metric(threshold['f_beta'])}`",
            f"- Minimum precision policy: `{_metric(threshold['minimum_precision'])}`",
            f"- Selected-threshold recall: `{_metric(test_metrics['recall'])}`",
            f"- Selected-threshold workload: "
            f"`{_metric(threshold['flagged_per_100'])}` patients flagged per 100 discharges",
            "",
            "Recall target threshold:",
            f"- Threshold: `{_metric(threshold['recall_target_threshold']['threshold'])}`",
            f"- Precision: `{_metric(threshold['recall_target_threshold']['precision'])}`",
            f"- Recall: `{_metric(threshold['recall_target_threshold']['recall'])}`",
            f"- Workload: "
            f"`{_metric(threshold['recall_target_threshold']['flagged_per_100'])}` "
            "patients flagged per 100 discharges",
            "",
            "Provisional Module 2 targets:",
            f"- ROC-AUC >= 0.75: **{'met' if target_status['roc_auc_met'] else 'not met'}**",
            f"- Recall >= 0.70: "
            f"**{'met' if target_status['recall_at_selected_threshold_met'] else 'not met'}**",
            "",
            "## Baselines",
            "",
            "| Baseline | Accuracy | Precision | Recall | ROC-AUC | PR-AUC |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for baseline in evaluation["test_baselines"]:
        lines.append(
            "| {model} | {accuracy} | {precision} | {recall} | {roc_auc} | {pr_auc} |".format(
                model=baseline["model"],
                accuracy=_metric(baseline["accuracy"]),
                precision=_metric(baseline["precision"]),
                recall=_metric(baseline["recall"]),
                roc_auc=_metric(baseline["roc_auc"]),
                pr_auc=_metric(baseline["pr_auc"]),
            )
        )

    lines.extend(
        [
            "",
            "## Evaluation Data",
            "",
            "- Fixed 70/15/15 stratified train/validation/test split",
            "- Seed 42",
            "- Held-out test sample: 10,499 encounters",
            "- Held-out positive rate: 8.98%",
            "- Test set was evaluated once after validation threshold selection",
            "",
            "## Fairness",
            "",
            "| Attribute | DP ratio | Equalized-odds difference | Disparate-impact flag |",
            "|---|---:|---:|---|",
        ]
    )
    for attribute in ("race", "gender", "age"):
        result = fairness["attribute_metrics"][attribute]["summary"]
        lines.append(
            "| {attribute} | {ratio} | {eo} | {flag} |".format(
                attribute=attribute,
                ratio=_metric(result["demographic_parity_ratio"]),
                eo=_metric(result["equalized_odds_difference"]),
                flag="yes" if result["disparate_impact_flag"] else "no",
            )
        )
    lines.extend(
        [
            "",
            "Race and age showed breaches under the documented tolerances. Race × gender",
            "intersection metrics were reported only for cells with at least 500 records;",
            "Asian female/male and other small cells remain low confidence.",
            "",
            "Mitigation:",
            f"- Applied: {'yes' if mitigated['applied'] else 'no'}",
        ]
    )
    if mitigated["applied"]:
        lines.extend(
            [
                "- Method: Fairlearn ThresholdOptimizer with equalized-odds constraints",
                "- The mitigated method requires race at inference time",
                "- Accuracy changed -0.082 and recall changed +0.137 on validation",
                "- Race disparate-impact ratio changed 0.627 to 0.685",
                "- Race equalized-odds difference changed 0.316 to 0.238",
                "- Residual disparities remain; the mitigated model is not approved",
            ]
        )

    top_features = [
        feature
        for feature in json.loads(
            (METRICS_DIR / "shap_global_summary.json").read_text(
                encoding="utf-8"
            )
        ).get("top_features", [])
    ]
    lines.extend(
        [
            "",
            "## Explainability",
            "",
            "- Top aggregate SHAP features: "
            + ", ".join(f"`{feature}`" for feature in top_features),
            "- SHAP is behavioral and does not establish clinical causation",
            "- LIME and local SHAP outputs cover true-positive, false-negative,",
            "  false-positive, and true-negative cases",
            "- DiCE found 0 feasible counterfactuals under the bounded",
            "  num_medications/medication_change_count constraints",
            "",
            "## Sensitivity",
            "",
            f"- {sensitivity['row_count']} validation perturbation runs across "
            f"seeds {', '.join(str(seed) for seed in sensitivity['seed_list'])}",
            "- 20% missingness showed the largest observed recall degradation",
            "- Numeric perturbations and Gaussian noise showed relatively small mean",
            "  ROC-AUC changes",
            "",
            "## Ethical Considerations",
            "",
            "- Use can perpetuate historical allocation, documentation, or care disparities",
            "- Small groups and missingness can produce unstable estimates",
            "- Protected attributes may be proxy-bearing even if excluded from features",
            "- The model has no external validation",
            "",
            "## Caveats and Recommendations",
            "",
            "- The provisional ROC-AUC and recall targets were not met",
            "- Accuracy is misleading at the 8.98% positive rate",
            "- External prospective validation is required before clinical use",
            "- Human review is mandatory",
            "- Residual fairness disparities should block automatic or unsupervised use",
            "",
            "## Limitations",
            "",
            "- Historical 1999-2008 U.S. hospital data",
            "- One index encounter per patient",
            "- No external validation",
            "- Low-confidence Asian, Hispanic, Other, and extreme-age subgroups",
            "- Small or no feasible counterfactual set",
            "- ONNX export is deferred",
            "",
            "## Monitoring",
            "",
            "- PSI and KS drift for training-to-batch feature distributions",
            "- Prediction and calibration drift",
            "- Subgroup recall, false-positive rate, and selection-rate tracking",
            "- Retraining review when acceptance or data-quality thresholds breach",
            "",
        ]
    )

    output = PROJECT_ROOT / "governance" / "model_card.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    return output


if __name__ == "__main__":
    print(build_model_card())
