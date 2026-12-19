"""Generate global SHAP summaries for the selected logistic regression model."""

from __future__ import annotations

import json
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

from src.governance.audit_logger import audited
from src.models.config_models import FIGURES_DIR, METRICS_DIR, SEED
from src.explain._common import (
    aggregate_transformed_features,
    dense_array,
    load_explanation_context,
    numeric_display_values,
)

logger = logging.getLogger(__name__)


def _stratified_sample(
    features: pd.DataFrame,
    labels: pd.Series,
    sample_size: int,
    seed: int,
) -> pd.DataFrame:
    """Draw a reproducible class-stratified sample, capped by data size."""
    sample_size = min(sample_size, len(features))
    if sample_size == len(features):
        return features.copy()
    sample, _ = train_test_split(
        features,
        train_size=sample_size,
        random_state=seed,
        stratify=labels,
    )
    return sample


@audited("SHAP_GLOBAL", "selected_model_features", "global_shap_summary")
def run_global_shap(
    background_size: int = 1000,
    explanation_size: int = 1000,
) -> dict[str, object]:
    """Save aggregate SHAP beeswarm, bar, dependence plots, and summary JSON."""
    if background_size < 2 or explanation_size < 2:
        raise ValueError("SHAP background and explanation samples must be at least two")

    context = load_explanation_context()
    features = context["features"]
    labels = context["labels"]
    train_features = features.iloc[context["train_indices"]]
    train_labels = labels.iloc[context["train_indices"]]
    background = _stratified_sample(
        train_features,
        train_labels,
        background_size,
        SEED,
    )
    explained = _stratified_sample(
        train_features,
        train_labels,
        explanation_size,
        SEED + 1,
    )

    pipeline = context["model"]
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    transformed_background = dense_array(preprocessor.transform(background))
    transformed_explained = dense_array(preprocessor.transform(explained))
    transformed_names = list(preprocessor.get_feature_names_out())

    explainer = shap.LinearExplainer(classifier, transformed_background)
    values = explainer.shap_values(transformed_explained)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values, dtype=float)
    grouped_values, grouped_names = aggregate_transformed_features(
        values,
        transformed_names,
        list(features.columns),
    )
    grouped_data = numeric_display_values(explained[grouped_names])

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    shap.summary_plot(
        grouped_values,
        grouped_data.to_numpy(),
        feature_names=grouped_names,
        max_display=min(20, len(grouped_names)),
        show=False,
    )
    plt.gcf().set_size_inches(10, 8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    mean_absolute = np.abs(grouped_values).mean(axis=0)
    ranking = np.argsort(mean_absolute)[::-1]
    top_features = [grouped_names[index] for index in ranking[: min(3, len(ranking))]]
    bar_indices = ranking[: min(20, len(ranking))]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(
        [grouped_names[index] for index in bar_indices][::-1],
        mean_absolute[bar_indices][::-1],
        color="#4472C4",
    )
    ax.set_xlabel("Mean absolute SHAP contribution (log-odds)")
    ax.set_title("Global feature importance")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "shap_bar.png", dpi=150)
    plt.close(fig)

    for feature in top_features:
        feature_index = grouped_names.index(feature)
        values_for_feature = grouped_data[feature].to_numpy(dtype=float)
        shap_for_feature = grouped_values[:, feature_index]
        fig, ax = plt.subplots(figsize=(7, 5))
        if pd.api.types.is_numeric_dtype(explained[feature]):
            ax.scatter(values_for_feature, shap_for_feature, alpha=0.28, s=12)
            ax.set_xlabel(feature)
        else:
            categories = pd.Categorical(explained[feature])
            category_codes = categories.codes
            unique_codes = np.unique(category_codes)
            ax.boxplot(
                [
                    shap_for_feature[category_codes == code]
                    for code in unique_codes
                ],
                tick_labels=[
                    str(categories.categories[code]) for code in unique_codes
                ],
                showfliers=False,
            )
            ax.tick_params(axis="x", labelrotation=30)
            ax.set_xlabel(feature)
        ax.set_ylabel("Aggregated SHAP contribution (log-odds)")
        ax.set_title(f"SHAP dependence: {feature}")
        fig.tight_layout()
        safe_name = "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in feature
        )
        fig.savefig(FIGURES_DIR / f"shap_dependence_{safe_name}.png", dpi=150)
        plt.close(fig)

    summary = {
        "model_run_id": context["run_id"],
        "explainer": "LinearExplainer",
        "output_scale": "log-odds; contributions grouped by original feature",
        "background_sample_size": int(len(background)),
        "explanation_sample_size": int(len(explained)),
        "stratified_by_target": True,
        "global_mean_absolute_shap": {
            grouped_names[index]: float(mean_absolute[index])
            for index in ranking
        },
        "top_features": top_features,
        "interpretation_caveat": (
            "SHAP describes this model's behaviour and associations; it does not "
            "establish clinical causation or treatment effects."
        ),
        "patient_level_rows_written": False,
    }
    (METRICS_DIR / "shap_global_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    logger.info("SHAP summary:\n%s", json.dumps(run_global_shap(), indent=2))
