"""Population stability and distribution monitoring helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def psi(
    reference: pd.Series,
    current: pd.Series,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """Calculate Population Stability Index for numeric or categorical values."""
    if bins < 1:
        raise ValueError("bins must be at least one")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    reference_values = reference.dropna()
    current_values = current.dropna()
    if reference_values.empty:
        raise ValueError("reference series must contain observed values")

    if pd.api.types.is_numeric_dtype(reference_values):
        quantiles = np.linspace(0, 1, bins + 1)
        breaks = np.unique(reference_values.quantile(quantiles).to_numpy(dtype=float))
        if len(breaks) < 2:
            return 0.0
        reference_counts, _ = np.histogram(reference_values, bins=breaks)
        current_counts, _ = np.histogram(current_values, bins=breaks)
    else:
        categories = set(reference_values.astype(str)) | set(current_values.astype(str))
        reference_strings = reference_values.astype(str)
        current_strings = current_values.astype(str)
        reference_counts = np.array(
            [np.sum(reference_strings == category) for category in categories]
        )
        current_counts = np.array(
            [np.sum(current_strings == category) for category in categories]
        )

    reference_share = reference_counts / max(reference_counts.sum(), 1)
    current_share = current_counts / max(current_counts.sum(), 1)
    reference_share = np.clip(reference_share, epsilon, 1)
    current_share = np.clip(current_share, epsilon, 1)
    return float(
        np.sum(
            (current_share - reference_share)
            * np.log(current_share / reference_share)
        )
    )


def ks_statistic(reference: pd.Series, current: pd.Series) -> float:
    """Calculate the Kolmogorov-Smirnov statistic for numeric features."""
    reference_values = reference.dropna().to_numpy(dtype=float)
    current_values = current.dropna().to_numpy(dtype=float)
    if reference_values.size == 0 or current_values.size == 0:
        raise ValueError("reference and current series must contain observed values")
    return float(ks_2samp(reference_values, current_values).statistic)


def monitoring_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
) -> pd.DataFrame:
    """Compute PSI and KS by shared feature column."""
    shared = [column for column in reference if column in current]
    rows = []
    for column in shared:
        row = {
            "feature": column,
            "psi": psi(reference[column], current[column]),
        }
        if pd.api.types.is_numeric_dtype(reference[column]):
            row["ks"] = ks_statistic(reference[column], current[column])
        else:
            row["ks"] = None
        rows.append(row)
    return pd.DataFrame(rows)
