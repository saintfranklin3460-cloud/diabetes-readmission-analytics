"""Ethical Compliance Dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components.charts import fairness_group_chart
from dashboard.components.loaders import load_csv, load_json
from dashboard.components.theme import percent


def render() -> None:
    """Render fairness groups, tolerances, and mitigation comparison."""
    st.title("Fairness & Ethics")
    st.info("Ethical Compliance Dashboard")

    report = load_json("fairness_report.json")
    mitigation = load_json("mitigation_comparison.json")
    frame = load_csv("fairness_group_metrics.csv")
    if not report or frame.empty:
        st.warning("Fairness assets are unavailable. No fairness results are shown.")
        return

    attribute = st.selectbox(
        "Attribute",
        ["race", "gender", "age", "race_x_gender"],
        format_func=lambda value: value.replace("_", " ").title(),
    )
    groups = frame[frame["attribute"] == attribute].copy()
    race_x_gender = frame[frame["attribute"] == "race_x_gender"]
    if attribute == "race_x_gender" and not race_x_gender.empty:
        groups = race_x_gender[race_x_gender["count"] >= 500].copy()
        if groups.empty:
            st.info("No race-by-gender cells meet the minimum count of 500.")
            return
    if groups.empty:
        st.info("No group results are available for this attribute.")
        return

    st.subheader("Group table")
    display = groups.copy()
    for column in ("base_rate", "selection_rate", "recall", "false_positive_rate", "precision"):
        display[column] = display[column].map(lambda value: percent(float(value)))
    display["low_confidence"] = display["count"].map(
        lambda value: "Yes" if int(value) < 500 else "No"
    )
    st.dataframe(
        display[
            [
                "group",
                "count",
                "base_rate",
                "selection_rate",
                "recall",
                "false_positive_rate",
                "precision",
                "low_confidence",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.caption("Groups with fewer than 500 records are marked low confidence.")

    overall = float(report.get("validation_positive_rate", 0))
    metric_specs = [
        ("selection_rate", "Share flagged", overall),
        ("recall", "Recall", None),
        ("false_positive_rate", "False alarm rate", None),
        ("precision", "Precision", None),
    ]
    for column, title, line in metric_specs:
        numeric = groups.copy()
        numeric[column] = pd.to_numeric(numeric[column], errors="coerce")
        st.plotly_chart(
            fairness_group_chart(numeric, column, title, line),
            use_container_width=True,
        )
        st.caption(f"{title} for each {attribute.replace('_', ' ')} group.")

    thresholds = report.get("thresholds", {})
    di_threshold = float(thresholds.get("disparate_impact_ratio", 0.80))
    eo_threshold = float(thresholds.get("equalized_odds_difference", 0.10))
    race_summary = report.get("attribute_metrics", {}).get("race", {}).get("summary", {})
    di = float(race_summary.get("disparate_impact_ratio", 0))
    eo = float(race_summary.get("equalized_odds_difference", 1))
    cards = st.columns(2)
    with cards[0]:
        st.metric("Disparate impact ratio", f"{di:.3f}")
        st.caption("A ratio of 1.0 means every group was flagged at the same rate.")
        status = "Within tolerance" if di >= di_threshold else "Outside tolerance"
        st.markdown(f"**Status: {status}**")
    with cards[1]:
        st.metric("Equalized odds difference", f"{eo:.3f}")
        st.caption("Smaller differences describe more similar error rates across groups.")
        status = "Within tolerance" if eo <= eo_threshold else "Outside tolerance"
        st.markdown(f"**Status: {status}**")

    tab1, tab2 = st.tabs(["How to read this page", "Before/after mitigation"])
    with tab1:
        st.markdown(
            "- **Demographic parity:** compares selection rates across groups.\n"
            "- **Equalized odds:** compares recall and false-alarm rates across groups.\n"
            "- **Disparate impact:** compares each group's selection rate with a tolerance-based baseline.\n"
            "- **Selection rate:** share of a group above the model threshold.\n"
            "- **Recall:** share of actual readmissions that the model flagged.\n"
            "- Equal selection rates are not automatically the right goal when underlying rates differ."
        )
    with tab2:
        mitigation_data = mitigation.get("mitigation", {}) if mitigation else {}
        comparison = mitigation_data.get("comparison", [])
        if not comparison:
            st.info("Mitigation comparison asset is unavailable.")
        else:
            comparison_frame = pd.DataFrame(comparison)
            st.dataframe(
                comparison_frame[
                    [
                        "model",
                        "accuracy",
                        "precision",
                        "recall",
                        "disparate_impact_ratio",
                        "equalized_odds_difference",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
            st.write(mitigation_data.get("tradeoff", "Validation-only mitigation tradeoffs are unavailable."))
            st.write(
                "The mitigated approach requires race at prediction time. "
                "Residual fairness gaps remain."
            )
