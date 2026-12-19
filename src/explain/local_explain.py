"""Create privacy-conscious local SHAP and LIME explanations."""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from src.explain._common import (
    aggregate_transformed_features,
    dense_array,
    load_explanation_context,
)
from src.governance.audit_logger import audited
from src.models.config_models import FIGURES_DIR, METRICS_DIR, SEED

logger = logging.getLogger(__name__)


def _encoded_for_lime(
    frame: pd.DataFrame,
    categorical_columns: list[str],
    categories: dict[str, list[Any]],
) -> np.ndarray:
    """Encode categorical values as training-category indices for LIME."""
    encoded = pd.DataFrame(index=frame.index)
    for column in frame.columns:
        if column in categorical_columns:
            category_codes = {value: index for index, value in enumerate(categories[column])}
            encoded[column] = (
                frame[column]
                .map(category_codes)
                .fillna(-1)
                .astype(float)
            )
        else:
            encoded[column] = pd.to_numeric(frame[column], errors="coerce")
    return encoded.to_numpy(dtype=float)


def _local_cases(
    labels: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
) -> list[int]:
    """Select one of each confusion-matrix outcome without exporting row data."""
    predicted = probabilities >= threshold
    actual = labels.to_numpy(dtype=int)
    masks = {
        "case_1": (actual == 1) & predicted,
        "case_2": (actual == 1) & ~predicted,
        "case_3": (actual == 0) & predicted,
        "case_4": (actual == 0) & ~predicted,
    }
    selected: list[int] = []
    for case_name, mask in masks.items():
        candidates = np.flatnonzero(mask)
        if not len(candidates):
            raise RuntimeError(f"No test example available for {case_name}")
        selected.append(int(candidates[0]))
    return selected


@audited("LOCAL_EXPLAIN", "selected_model_features", "aggregate_local_explanation")
def run_local_explanations(background_size: int = 500) -> dict[str, Any]:
    """Write anonymized SHAP waterfalls, LIME plots, and aggregate-only summaries."""
    if background_size < 10:
        raise ValueError("LIME background sample must contain at least ten rows")
    context = load_explanation_context()
    features = context["features"]
    labels = context["labels"]
    train_features = features.iloc[context["train_indices"]]
    test_features = features.iloc[context["test_indices"]]
    test_labels = labels.iloc[context["test_indices"]]
    probabilities = context["model"].predict_proba(test_features)[:, 1]
    selected_indices = _local_cases(test_labels, probabilities, context["threshold"])
    selected_features = test_features.iloc[selected_indices]

    pipeline = context["model"]
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    rng = np.random.default_rng(SEED)
    background_size = min(background_size, len(train_features))
    background_indices = rng.choice(
        len(train_features),
        size=background_size,
        replace=False,
    )
    transformed_background = dense_array(
        preprocessor.transform(train_features.iloc[background_indices])
    )
    transformed_cases = dense_array(preprocessor.transform(selected_features))
    transformed_names = list(preprocessor.get_feature_names_out())
    shap_explainer = shap.LinearExplainer(classifier, transformed_background)
    raw_shap_values = shap_explainer.shap_values(transformed_cases)
    if isinstance(raw_shap_values, list):
        raw_shap_values = raw_shap_values[-1]
    raw_shap_values = np.asarray(raw_shap_values, dtype=float)
    grouped_values, grouped_names = aggregate_transformed_features(
        raw_shap_values,
        transformed_names,
        list(features.columns),
    )

    categorical_columns = [
        column
        for column in train_features
        if not pd.api.types.is_numeric_dtype(train_features[column])
    ]
    categories = {
        column: list(pd.unique(train_features[column].dropna()))
        for column in categorical_columns
    }
    lime_background = _encoded_for_lime(
        train_features.iloc[background_indices],
        categorical_columns,
        categories,
    )
    lime_cases = _encoded_for_lime(
        selected_features,
        categorical_columns,
        categories,
    )
    feature_names = list(features.columns)
    categorical_indices = [
        feature_names.index(column) for column in categorical_columns
    ]
    categorical_names = {
        feature_names.index(column): [
            str(category) for category in categories[column]
        ]
        for column in categorical_columns
    }

    def lime_predict(matrix: np.ndarray) -> np.ndarray:
        """Restore category labels before passing perturbations to the model."""
        proposed = pd.DataFrame(matrix, columns=feature_names)
        for column in categorical_columns:
            category_values = categories[column]
            codes = np.rint(proposed[column].to_numpy(dtype=float)).astype(int)
            proposed[column] = [
                category_values[code] if 0 <= code < len(category_values) else np.nan
                for code in codes
            ]
        return pipeline.predict_proba(proposed)

    lime_explainer = LimeTabularExplainer(
        lime_background,
        feature_names=feature_names,
        class_names=["not_readmitted", "readmitted"],
        categorical_features=categorical_indices,
        categorical_names=categorical_names,
        discretize_continuous=True,
        random_state=SEED,
        mode="classification",
    )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    absolute_weight_totals: dict[str, list[float]] = defaultdict(list)
    lime_feature_counts: Counter[str] = Counter()
    for index, case_name in enumerate(
        ("case_1", "case_2", "case_3", "case_4")
    ):
        shap_explanation = shap.Explanation(
            values=grouped_values[index],
            base_values=float(np.asarray(shap_explainer.expected_value).reshape(-1)[-1]),
            feature_names=grouped_names,
        )
        shap.plots.waterfall(
            shap_explanation,
            max_display=10,
            show=False,
        )
        plt.gcf().suptitle("Local SHAP explanation (feature values omitted)")
        plt.tight_layout()
        plt.savefig(
            FIGURES_DIR / f"shap_waterfall_{case_name}.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

        lime_exp = lime_explainer.explain_instance(
            lime_cases[index],
            lime_predict,
            labels=(1,),
            num_features=min(10, len(feature_names)),
            num_samples=1000,
        )
        local_weights = lime_exp.local_exp[1]
        local_weights = sorted(local_weights, key=lambda item: abs(item[1]), reverse=True)
        top_weights = local_weights[: min(10, len(local_weights))]
        for feature_index, weight in top_weights:
            feature = feature_names[feature_index]
            absolute_weight_totals[feature].append(abs(float(weight)))
            lime_feature_counts[feature] += 1

        fig, ax = plt.subplots(figsize=(8, 5))
        plot_names = [feature_names[feature_index] for feature_index, _ in top_weights]
        plot_values = [float(weight) for _, weight in top_weights]
        colors = ["#C0504D" if value < 0 else "#4472C4" for value in plot_values]
        ax.barh(plot_names[::-1], plot_values[::-1], color=colors[::-1])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Local LIME contribution")
        ax.set_title("Local LIME explanation (feature values omitted)")
        fig.tight_layout()
        fig.savefig(
            FIGURES_DIR / f"lime_explanation_{case_name}.png",
            dpi=150,
        )
        plt.close(fig)

    summary = {
        "model_run_id": context["run_id"],
        "case_count": len(selected_indices),
        "case_types": [
            "true_positive",
            "false_negative",
            "false_positive",
            "true_negative",
        ],
        "background_size": int(background_size),
        "lime_samples_per_case": 1000,
        "top_lime_feature_frequency": dict(lime_feature_counts.most_common(10)),
        "mean_absolute_lime_weight_by_feature": {
            feature: float(np.mean(weights))
            for feature, weights in sorted(
                absolute_weight_totals.items(),
                key=lambda item: np.mean(item[1]),
                reverse=True,
            )[:10]
        },
        "feature_values_and_identifiers_saved": False,
        "interpretation_caveat": (
            "Local explanations describe selected model outputs only and do not "
            "establish clinical causation."
        ),
    }
    (METRICS_DIR / "local_explanation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    logger.info(
        "Aggregate local explanation summary:\n%s",
        json.dumps(run_local_explanations(), indent=2),
    )
