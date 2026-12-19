"""Dummy baselines and validation metric calculation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


def baseline_metrics(
    y_true: pd.Series,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute baseline validation metrics."""
    predictions = (probabilities >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "brier": float(brier_score_loss(y_true, probabilities)),
    }


def fit_baselines(preprocessor: object, X_train: pd.DataFrame, y_train: pd.Series) -> dict[str, Pipeline]:
    """Fit both dummy baselines with a shared preprocessing pipeline."""
    fitted: dict[str, Pipeline] = {}
    for strategy in ("most_frequent", "stratified"):
        pipeline = Pipeline(
            [
                ("preprocessor", preprocessor),
                ("classifier", DummyClassifier(strategy=strategy, random_state=42)),
            ]
        )
        pipeline.fit(X_train, y_train)
        fitted[strategy] = pipeline
    return fitted
