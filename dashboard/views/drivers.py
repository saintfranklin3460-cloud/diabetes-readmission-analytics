"""Global and business-readable model driver explanations."""

from __future__ import annotations

import streamlit as st

from dashboard.components.charts import horizontal_contribution_chart
from dashboard.components.loaders import load_json
from dashboard.components.text import FEATURE_LABELS


def render() -> None:
    """Render aggregate feature importance."""
    st.title("What Drives Predictions")
    summary = load_json("shap_global_summary.json")
    if not summary:
        st.warning("SHAP summary asset is unavailable.")
        return

    importance = summary.get("global_mean_absolute_shap", {})
    ranked = sorted(importance.items(), key=lambda item: float(item[1]), reverse=True)[:8]
    labels = [FEATURE_LABELS.get(name, name.replace("_", " ").title()) for name, _ in ranked]
    values = [float(value) for _, value in ranked]
    st.plotly_chart(
        horizontal_contribution_chart(
            labels,
            values,
            "Top features are associated with larger model changes",
        ),
        use_container_width=True,
    )
    st.caption(
        "Mean absolute SHAP contribution aggregated to original feature names. "
        "This is model behaviour, not a measured cause."
    )

    for name, value in ranked:
        label = FEATURE_LABELS.get(name, name.replace("_", " ").title())
        st.markdown(f"**{label}:** {value:.3f} mean absolute contribution.")

    st.info(
        "Some top features, including missing-information flags, reflect how records "
        "are completed rather than patient biology. The explanation describes model "
        "behaviour, not cause and effect."
    )
