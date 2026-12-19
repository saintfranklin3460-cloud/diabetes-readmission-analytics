"""Fast synthetic smoke tests for Stage 1 baseline training."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.models.baseline import baseline_metrics, fit_baselines
from src.models.train import (
    _mlflow_input_example,
    build_training_pipeline,
    candidate_definitions,
    validation_metrics,
)


def test_baselines_and_metrics_on_synthetic_data():
    X = pd.DataFrame({"x": np.arange(100)})
    y = pd.Series([1 if index % 10 == 0 else 0 for index in range(100)])
    preprocessor = ColumnTransformer([("numeric", StandardScaler(), ["x"])])
    baselines = fit_baselines(preprocessor, X.iloc[:70], y.iloc[:70])

    assert set(baselines) == {"most_frequent", "stratified"}
    predictions = baselines["most_frequent"].predict_proba(X.iloc[70:])
    positive_probability = predictions[:, -1]
    metrics = baseline_metrics(y.iloc[70:], positive_probability)
    assert set(metrics) == {"accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier"}


def test_candidate_definitions_cover_required_models():
    candidates = candidate_definitions()
    assert set(candidates) == {
        "logistic_regression",
        "random_forest",
        "gradient_boosting_xgboost",
    }


def test_validation_metrics_synthetic():
    y = pd.Series([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])
    metrics = validation_metrics(y, probabilities)
    assert set(metrics) == {"accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier"}
    assert metrics["accuracy"] == 1.0


def test_mlflow_example_makes_integer_features_nullable_safe():
    frame = pd.DataFrame(
        {
            "count": pd.Series([1, 2], dtype="int64"),
            "small_count": pd.Series([1, 2], dtype="int8"),
            "medium_count": pd.Series([1, 2], dtype="int16"),
            "group": ["A", "B"],
        }
    )
    example = _mlflow_input_example(frame)

    assert str(example["count"].dtype) == "float64"
    assert str(example["small_count"].dtype) == "float64"
    assert str(example["medium_count"].dtype) == "float64"
    assert example["group"].equals(frame["group"])


def test_smote_pipeline_keeps_resampling_inside_training():
    X = pd.DataFrame({"x": np.arange(20)})
    y = pd.Series([0] * 10 + [1] * 10)
    preprocessor = ColumnTransformer([("numeric", StandardScaler(), ["x"])])
    pipeline = build_training_pipeline(
        preprocessor,
        DummyClassifier(strategy="most_frequent"),
        "smote",
    )

    pipeline.fit(X, y)
    assert "smote" in pipeline.named_steps


def test_smote_does_not_combine_with_classifier_class_weight():
    preprocessor = ColumnTransformer([("numeric", StandardScaler(), ["x"])])
    classifier = LogisticRegression(class_weight="balanced")
    pipeline = build_training_pipeline(preprocessor, classifier, "smote")

    assert pipeline.named_steps["classifier"].class_weight is None
    assert classifier.class_weight == "balanced"
