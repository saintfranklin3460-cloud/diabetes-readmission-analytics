"""Build leakage-safe preprocessing pipelines from the feature specification."""

from __future__ import annotations

import json
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


def build_preprocessor(
    feature_spec_path: str | Path,
    feature_columns: list[str],
    protected_in_features: bool = False,
) -> ColumnTransformer:
    """Create preprocessing fitted only by the downstream training pipeline."""
    spec = json.loads(Path(feature_spec_path).read_text(encoding="utf-8"))
    numeric = [column for column in spec["numeric"] if column in feature_columns]
    categorical = [column for column in spec["categorical"] if column in feature_columns]
    ordinal = [column for column in spec["ordinal"] if column in feature_columns]
    if not protected_in_features:
        categorical = [column for column in categorical if column not in ("race", "gender")]
        ordinal = [column for column in ordinal if column != "age"] or ordinal

    transformers = []
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
                    ]
                ),
                categorical,
            )
        )
    if ordinal:
        age_brackets = [f"[{start}-{start + 10})" for start in range(0, 100, 10)]
        transformers.append(
            (
                "ordinal",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OrdinalEncoder(categories=[age_brackets], handle_unknown="use_encoded_value", unknown_value=-1)),
                    ]
                ),
                ordinal,
            )
        )
    if not transformers:
        raise ValueError("No model features remain after exclusions")
    return ColumnTransformer(transformers=transformers, remainder="drop")
