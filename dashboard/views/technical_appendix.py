"""Technical appendix for detailed review."""

from __future__ import annotations

import streamlit as st

from dashboard.components.loaders import asset_figure, load_json


def render() -> None:
    """Render metrics, figures, sensitivity, and manifest details."""
    st.title("Technical Appendix")
    metrics = load_json("model_metrics.json")
    manifest = load_json("assets_manifest.json")
    if not metrics:
        st.warning("Model metrics asset is unavailable.")
        return

    test = metrics.get("test_metrics", {})
    intervals = metrics.get("test_metric_confidence_intervals_95", {})
    rows = []
    for name in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier"):
        interval = intervals.get(name, {})
        rows.append(
            {
                "Metric": name,
                "Value": test.get(name),
                "95% lower": interval.get("lower"),
                "95% upper": interval.get("upper"),
            }
        )
    st.subheader("Held-out metrics")
    st.dataframe(rows, use_container_width=True, hide_index=True)

    threshold = metrics.get("threshold_selection", {})
    st.subheader("Threshold and confusion matrix")
    st.write(f"Selected threshold: {float(threshold.get('threshold', metrics.get('threshold', 0))):.4f}")
    for name in ("confusion_matrix.png", "roc_curve.png", "calibration_curve.png"):
        path = asset_figure(name)
        if path:
            st.image(str(path), caption=name.replace("_", " ").replace(".png", "").title())

    st.subheader("Precision-recall and SHAP")
    for name in ("shap_summary.png", "shap_bar.png"):
        path = asset_figure(name)
        if path:
            st.image(str(path), caption=name.replace("_", " ").replace(".png", "").title())

    sensitivity = load_json("sensitivity_summary.json")
    st.subheader("Sensitivity summary")
    if sensitivity:
        st.write(f"Evaluation partition: {sensitivity.get('evaluation_partition', 'unavailable')}")
        st.dataframe(
            sensitivity.get("perturbation_summary", []),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Sensitivity summary is unavailable.")

    counterfactuals = load_json("counterfactual_summary.json")
    st.subheader("Counterfactual summary")
    if counterfactuals:
        st.write(
            f"No feasible counterfactual was found: "
            f"{int(counterfactuals.get('total_feasible', 0))} feasible of "
            f"{int(counterfactuals.get('total_generated', 0))} generated."
        )
        for limitation in counterfactuals.get("limitations", []):
            st.write(f"- {limitation}")
    else:
        st.info("Counterfactual summary is unavailable.")

    st.subheader("Validation and registry details")
    st.write(f"Model version: {metrics.get('model_version', 'unavailable')}")
    st.write(f"MLflow run: {metrics.get('validation_metrics', {}).get('run_id', 'unavailable')}")
    st.write(
        f"Training date: {metrics.get('training_date', 'unavailable')}"
    )
    st.write("Hyperparameters: detailed hyperparameters are unavailable in model_metrics.json.")
    if manifest:
        st.write(f"Asset build: {manifest.get('build_timestamp_utc', 'unavailable')}")
        st.write(f"Data/model source commit: {manifest.get('git_commit', 'unavailable')}")
