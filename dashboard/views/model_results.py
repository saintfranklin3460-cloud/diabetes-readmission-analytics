"""Held-out model results page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components.charts import baseline_chart, decile_chart
from dashboard.components.loaders import asset_figure, load_csv, load_json
from dashboard.components.text import CALIBRATION_NOTE, MODEL_RESULTS_INTRO
from dashboard.components.theme import count_per_hundred, percent


def render() -> None:
    """Render held-out results and baseline comparisons."""
    st.title("Model Results")
    st.write(MODEL_RESULTS_INTRO)

    metrics = load_json("model_metrics.json")
    if not metrics:
        st.warning("Model metrics asset is unavailable. No results are shown.")
        return

    test = metrics["test_metrics"]
    precision = float(test["precision"])
    recall = float(test["recall"])
    flagged = float(metrics["threshold_selection"]["flagged_per_100"]) / 100

    cards = st.columns(3)
    cards[0].metric(
        "Precision",
        percent(precision),
        help="Share of flagged discharges that were actually readmitted.",
    )
    cards[0].caption(
        f"Of 100 patients flagged, about {count_per_hundred(precision)} "
        "were actually readmitted within 30 days."
    )
    cards[1].metric(
        "Recall",
        percent(recall),
        help="Share of actual readmissions that the model flagged.",
    )
    cards[1].caption(
        f"Of 100 patients who were readmitted, the model flagged about "
        f"{count_per_hundred(recall)}."
    )
    cards[2].metric(
        "Discharges flagged",
        percent(flagged),
        help="Share of test discharges above the selected threshold.",
    )
    cards[2].caption(
        f"About {count_per_hundred(flagged)} of every 100 discharges "
        "would be flagged."
    )

    st.subheader("Score deciles")
    deciles = load_csv("score_deciles.csv")
    if deciles.empty:
        st.info("Score-decile results are not available.")
    else:
        deciles = deciles[
            pd.to_numeric(deciles["observed_readmission_rate"], errors="coerce").notna()
        ].copy()
        deciles["observed_readmission_rate"] = pd.to_numeric(
            deciles["observed_readmission_rate"]
        )
        deciles["n"] = pd.to_numeric(deciles["n"], errors="coerce")
        fig = decile_chart(deciles, float(metrics["positive_rate_test"]))
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Each bar shows observed readmission in one validation-score group. "
            "The dashed line is the overall held-out test rate."
        )

    st.subheader("Baseline comparison")
    st.plotly_chart(baseline_chart(metrics), use_container_width=True)
    st.caption(
        "The chart compares the champion model with two simple no-information "
        "baselines on the held-out test set."
    )

    targets = metrics["module2_targets"]
    roc_target_met = bool(targets["roc_auc_met"])
    recall_target_met = bool(targets["recall_at_selected_threshold_met"])
    st.subheader("Module 2 targets")
    st.write(
        f"ROC-AUC target: {percent(float(targets['roc_auc_target']))}. "
        f"Status: {'Met' if roc_target_met else 'Not met'}."
    )
    st.write(
        f"Recall target: {percent(float(targets['recall_target']))}. "
        f"Status: {'Met' if recall_target_met else 'Not met'}."
    )

    st.info(CALIBRATION_NOTE)

    calibration = asset_figure("calibration_curve.png")
    if calibration:
        st.image(str(calibration), caption="Calibration curve from Module 4.")
