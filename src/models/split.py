"""Create and persist the Module 4 train/validation/test split."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.models.config_models import SEED, SPLIT_INDICES_PATH


def make_split(
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Create fixed stratified 70/15/15 indices and 5-fold training CV."""
    train_indices, holdout_indices = train_test_split(
        np.arange(len(X)),
        test_size=0.30,
        random_state=SEED,
        stratify=y,
    )
    validation_indices, test_indices = train_test_split(
        holdout_indices,
        test_size=0.50,
        random_state=SEED,
        stratify=y.iloc[holdout_indices],
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_folds = [np.asarray(test) for _, test in cv.split(X.iloc[train_indices], y.iloc[train_indices])]
    split_payload = {
        "seed": SEED,
        "train_indices": train_indices.tolist(),
        "validation_indices": validation_indices.tolist(),
        "test_indices": test_indices.tolist(),
        "train_size": len(train_indices),
        "validation_size": len(validation_indices),
        "test_size": len(test_indices),
        "positive_rate_by_split": {
            "train": float(y.iloc[train_indices].mean()),
            "validation": float(y.iloc[validation_indices].mean()),
            "test": float(y.iloc[test_indices].mean()),
        },
    }
    SPLIT_INDICES_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_INDICES_PATH.write_text(json.dumps(split_payload, indent=2), encoding="utf-8")
    return train_indices, validation_indices, test_indices, cv_folds
