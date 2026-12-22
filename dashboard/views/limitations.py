"""Limitations and transparency."""

from __future__ import annotations

import streamlit as st
from pathlib import Path

from dashboard.components.loaders import load_json


def render() -> None:
    """Render model boundaries, privacy, and governance references."""
    st.title("Limitations & Transparency")
    left, right = st.columns(2)
    with left:
        st.subheader("What the model can do")
        st.markdown(
            "- Associate discharge-record patterns with estimated 30-day readmission risk.\n"
            "- Rank held-out discharges by a relative score.\n"
            "- Describe aggregate model performance and group differences."
        )
    with right:
        st.subheader("What the model cannot do")
        st.markdown(
            "- Establish a diagnosis or prove that a patient will return.\n"
            "- Replace clinical judgment or account for unrecorded circumstances.\n"
            "- Establish treatment effects or causal counterfactuals."
        )

    st.subheader("Limitations")
    st.markdown(
        "- The data covers US hospital encounters from 1999-2008.\n"
        "- The source may contain more than one encounter for each patient.\n"
        "- Held-out discrimination is modest; recall at the chosen threshold is limited.\n"
        "- Raw probabilities are not well calibrated after class weighting.\n"
        "- Some demographic groups are small, producing low-confidence estimates.\n"
        "- External validation is absent.\n"
        "- This is a research prototype and is not clinically validated."
    )

    st.subheader("Privacy and data boundaries")
    st.markdown(
        "- The application reads pseudonymised or synthetic information only.\n"
        "- No patient-level data is displayed or committed in dashboard assets.\n"
        "- No file-upload widgets are included.\n"
        "- User-entered values are not logged.\n"
        "- Group counts below privacy thresholds are suppressed."
    )

    report = load_json("fairness_report.json")
    st.subheader("Observed bias and mitigation")
    if report:
        findings = report.get("module2_findings", [])
        if findings:
            for finding in findings:
                st.write(str(finding))
        else:
            st.write(
                "Fairness results showed disparate selection and error rates across "
                "demographic groups."
            )
        mitigation = report.get("mitigation", {})
        residual = mitigation.get("residual_breaches", [])
        if residual:
            st.write("Residual gaps remained:")
            for item in residual:
                st.write(f"- {item}")
        st.write(
            "The mitigated approach needs race at prediction time and remains "
            "available only for research comparison."
        )
    else:
        st.info("Fairness report content is unavailable.")

    st.subheader("Governance references")
    model_card = Path(__file__).resolve().parents[2] / "governance" / "model_card.md"
    charter = Path(__file__).resolve().parents[2] / "governance" / "ethical_ai_charter.md"
    if model_card.is_file():
        with st.expander("Model Card"):
            st.markdown(model_card.read_text(encoding="utf-8"))
    if charter.is_file():
        with st.expander("Ethical AI Charter"):
            st.markdown(charter.read_text(encoding="utf-8"))
