"""Overview page."""

from __future__ import annotations

import streamlit as st

from dashboard.components.text import (
    OVERVIEW_AUDIENCE,
    OVERVIEW_DECISIONS,
    OVERVIEW_PLAIN_LANGUAGE,
    OVERVIEW_PROBLEM,
    OVERVIEW_TITLE,
)


def render() -> None:
    """Render the overview page."""
    st.title(OVERVIEW_TITLE)
    st.info(
        "Research prototype. Not for clinical use. Decision support only; "
        "human review required."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Why 30-day readmissions matter")
        st.write(OVERVIEW_PROBLEM)
        st.subheader("Who this dashboard is for")
        st.write(OVERVIEW_AUDIENCE)
    with col2:
        st.subheader("Which decisions this informs")
        st.write(OVERVIEW_DECISIONS)
        st.subheader("Ethics and compliance stakeholders")
        st.write(
            "Ethics, compliance, privacy, and model-governance stakeholders can "
            "review performance, fairness, limitations, and data boundaries."
        )

    st.subheader("Plain Language Model Explanation")
    for sentence in OVERVIEW_PLAIN_LANGUAGE:
        st.markdown(f"- {sentence}")
