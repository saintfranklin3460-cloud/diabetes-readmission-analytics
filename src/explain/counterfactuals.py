"""Generate aggregate-only, constrained DiCE counterfactual summaries."""

from __future__ import annotations

import json
import logging
from typing import Any

import dice_ml
import numpy as np
import pandas as pd
from raiutils.exceptions import UserConfigValidationException

from src.explain._common import load_explanation_context
from src.governance.audit_logger import audited
from src.models.config_models import METRICS_DIR, SEED

logger = logging.getLogger(__name__)


ACTIONABLE_PREFERENCE = ("num_medications", "medication_change_count")
IMMUTABLE_FEATURES = (
    "age",
    "race",
    "gender",
    "number_inpatient",
    "number_outpatient",
    "number_emergency",
    "total_prior_visits",
    "time_in_hospital",
)


def actionable_feature_names(feature_columns: list[str]) -> list[str]:
    """Return observed model features that can be changed in this prototype."""
    return [name for name in ACTIONABLE_PREFERENCE if name in feature_columns]


def select_high_risk_indices(
    probabilities: np.ndarray,
    threshold: float,
    count: int = 3,
) -> np.ndarray:
    """Choose flagged cases nearest the decision threshold for counterfactuals."""
    high_risk_indices = np.flatnonzero(probabilities >= threshold)
    if not len(high_risk_indices):
        raise RuntimeError("No high-risk test cases available for counterfactual analysis")
    closest_first = np.argsort(probabilities[high_risk_indices] - threshold)
    return high_risk_indices[closest_first[:count]]


def impute_counterfactual_query(
    query: pd.DataFrame,
    training_features: pd.DataFrame,
) -> pd.DataFrame:
    """Impute query missingness using training-only values for DiCE compatibility."""
    imputed = query.copy()
    for column in imputed.columns:
        if not imputed[column].isna().any():
            continue
        if pd.api.types.is_numeric_dtype(training_features[column]):
            fill_value = training_features[column].median()
        else:
            modes = training_features[column].mode(dropna=True)
            if modes.empty:
                raise ValueError(f"No training value available to impute {column}")
            fill_value = modes.iloc[0]
        if pd.isna(fill_value):
            raise ValueError(f"No valid training imputation value for {column}")
        imputed[column] = imputed[column].fillna(fill_value)
    return imputed


def summarize_candidate(
    original: pd.Series,
    candidate: pd.Series,
    actionable_features: list[str],
    predicted_probability: float,
    threshold: float,
) -> dict[str, Any]:
    """Describe actionable changes without including patient-level values."""
    changed = [
        feature
        for feature in actionable_features
        if not np.isclose(
            float(original[feature]),
            float(candidate[feature]),
            equal_nan=True,
        )
    ]
    risk_below_threshold = bool(predicted_probability < threshold)
    if changed and risk_below_threshold:
        description = (
            "The model score fell below its threshold after changes to "
            f"{', '.join(changed)}; this is a model-based scenario, not a "
            "clinical recommendation."
        )
    elif changed:
        description = (
            "Changes to "
            f"{', '.join(changed)} did not lower the model score below its threshold."
        )
    else:
        description = "No supported actionable feature changed."
    return {
        "feasible": bool(changed and risk_below_threshold),
        "actionable_change_count": len(changed),
        "changed_actionable_features": changed,
        "risk_below_threshold": risk_below_threshold,
        "what_would_need_to_change": description,
    }


@audited("COUNTERFACTUAL_EXPLAIN", "selected_model_features", "aggregate_counterfactual_report")
def run_counterfactuals(total_cfs: int = 3) -> dict[str, Any]:
    """Generate counterfactuals for three high-risk test cases and save aggregates."""
    if total_cfs < 1:
        raise ValueError("total_cfs must be at least one")
    np.random.seed(SEED)

    context = load_explanation_context()
    model = context["model"]
    features = context["features"]
    labels = context["labels"]
    train_features = features.iloc[context["train_indices"]]
    train_labels = labels.iloc[context["train_indices"]]
    test_features = features.iloc[context["test_indices"]]
    test_probabilities = model.predict_proba(test_features)[:, 1]
    threshold = context["threshold"]
    selected_indices = select_high_risk_indices(test_probabilities, threshold)
    actionable = actionable_feature_names(list(features.columns))
    if not actionable:
        raise RuntimeError("No supported actionable features are available in the model")

    model_data = train_features.copy()
    model_data["readmit_30d"] = train_labels.to_numpy()
    continuous_features = [
        column
        for column in train_features
        if pd.api.types.is_numeric_dtype(train_features[column])
    ]
    data_interface = dice_ml.Data(
        dataframe=model_data,
        continuous_features=continuous_features,
        outcome_name="readmit_30d",
    )
    model_interface = dice_ml.Model(
        model=model,
        backend="sklearn",
        model_type="classifier",
    )
    dice_explainer = dice_ml.Dice(
        data_interface,
        model_interface,
        method="random",
    )

    summaries: list[dict[str, Any]] = []
    candidate_summaries: list[dict[str, Any]] = []
    for case_number, selected_index in enumerate(selected_indices, start=1):
        query = impute_counterfactual_query(
            test_features.iloc[[selected_index]],
            train_features,
        )
        try:
            generated = dice_explainer.generate_counterfactuals(
                query,
                total_CFs=total_cfs,
                desired_class=0,
                features_to_vary=actionable,
                stopping_threshold=1.0 - threshold,
                sample_size=1000,
                random_seed=SEED,
                posthoc_sparsity_param=None,
                verbose=False,
            )
        except UserConfigValidationException:
            logger.warning(
                "No feasible counterfactual was found for one selected test case"
            )
            summaries.append(
                {
                    "case_number": case_number,
                    "generated_count": 0,
                    "feasible_count": 0,
                    "mean_actionable_changes": None,
                }
            )
            candidate_summaries.append(
                {
                    "case_number": case_number,
                    "candidate_number": None,
                    "feasible": False,
                    "what_would_need_to_change": (
                        "DiCE did not find a candidate within the configured constraints."
                    ),
                }
            )
            continue

        examples_list = getattr(generated, "cf_examples_list", [])
        if not examples_list or examples_list[0].final_cfs_df is None:
            summaries.append(
                {
                    "case_number": case_number,
                    "generated_count": 0,
                    "feasible_count": 0,
                    "mean_actionable_changes": None,
                }
            )
            candidate_summaries.append(
                {
                    "case_number": case_number,
                    "candidate_number": None,
                    "feasible": False,
                    "what_would_need_to_change": (
                        "DiCE did not find a candidate within the configured constraints."
                    ),
                }
            )
            continue

        candidate_frame = examples_list[0].final_cfs_df.drop(
            columns=["readmit_30d"],
            errors="ignore",
        )
        query_row = query.iloc[0]
        feasible_summaries: list[dict[str, Any]] = []
        for candidate_number, (_, candidate) in enumerate(
            candidate_frame.iterrows(),
            start=1,
        ):
            candidate = candidate.copy()
            for feature in actionable:
                candidate[feature] = int(round(float(candidate[feature])))
                lower = int(train_features[feature].min())
                upper = int(train_features[feature].max())
                candidate[feature] = min(max(candidate[feature], lower), upper)
            candidate_frame_single = pd.DataFrame([candidate], columns=features.columns)
            candidate_probability = float(model.predict_proba(candidate_frame_single)[0, 1])
            summary = summarize_candidate(
                query_row,
                candidate,
                actionable,
                candidate_probability,
                threshold,
            )
            feasible_summaries.append(summary)
            candidate_summaries.append(
                {
                    "case_number": case_number,
                    "candidate_number": candidate_number,
                    **summary,
                }
            )

        feasible = [item for item in feasible_summaries if item["feasible"]]
        summaries.append(
            {
                "case_number": case_number,
                "generated_count": int(len(feasible_summaries)),
                "feasible_count": int(len(feasible)),
                "mean_actionable_changes": (
                    float(np.mean([item["actionable_change_count"] for item in feasible]))
                    if feasible
                    else None
                ),
            }
        )

    report = {
        "model_run_id": context["run_id"],
        "generation_method": "DiCE random sampling",
        "candidate_sample_size": 1000,
        "case_selection": "flagged cases nearest the selected risk threshold",
        "requested_test_cases": int(len(selected_indices)),
        "counterfactuals_per_case": total_cfs,
        "actionable_features": actionable,
        "fixed_features": sorted(
            set(IMMUTABLE_FEATURES).intersection(features.columns)
            | (set(features.columns) - set(actionable))
        ),
        "a1c_tested_note": (
            "A1C tested is not an input feature in the selected model; A1Cresult is "
            "an observed model feature but is fixed here because this prototype "
            "cannot assert post-discharge actionability."
        ),
        "case_summaries": summaries,
        "counterfactual_summaries": candidate_summaries,
        "total_generated": int(sum(item["generated_count"] for item in summaries)),
        "total_feasible": int(sum(item["feasible_count"] for item in summaries)),
        "limitations": [
            "Counterfactuals are model-based what-if examples, not causal estimates.",
            "Medication-count edits do not establish clinical feasibility or safety.",
            "Age, protected attributes when present, prior history, and length of stay are fixed.",
            "DiCE does not verify availability, prescribing rules, or patient preference.",
            (
                "No feasible counterfactuals were found in the configured sample "
                "under the immutable/actionable feature constraints."
                if sum(item["feasible_count"] for item in summaries) == 0
                else "Counterfactual feasibility is limited to the configured sample."
            ),
        ],
        "patient_level_rows_written": False,
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (METRICS_DIR / "counterfactual_summary.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    logger.info(
        "Counterfactual summary:\n%s",
        json.dumps(run_counterfactuals(), indent=2),
    )
