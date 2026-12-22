"""Synthetic example predictions."""

from __future__ import annotations

import streamlit as st

from dashboard.components.loaders import load_json
from dashboard.components.text import FEATURE_LABELS


def render() -> None:
    """Render low, medium, and high synthetic personas."""
    st.title("Example Predictions")
    personas = load_json("personas.json")
    if not personas:
        st.warning("Synthetic persona asset is unavailable.")
        return

    for name in ("low", "medium", "high"):
        persona = personas.get(name)
        if not persona:
            continue
        with st.expander(f"{name.title()}-risk synthetic example", expanded=True):
            st.caption("Synthetic example, not a real patient")
            col1, col2 = st.columns(2)
            with col1:
                profile = persona["profile"]
                st.write(
                    f"Age: {profile.get('age', 'not shown')}; "
                    f"{profile.get('time_in_hospital', 'unknown')} hospital days; "
                    f"{profile.get('number_inpatient', 0)} prior inpatient stays."
                )
                st.write(
                    f"A1C: {profile.get('A1Cresult', 'unknown')}; "
                    f"{profile.get('num_medications', 'unknown')} medications."
                )
            with col2:
                st.metric("Relative risk band", str(persona["band"]).title())
                st.metric("Validation percentile", f"{float(persona['percentile']):.1f}")

            st.write("Top factors in the saved synthetic explanation:")
            for item in persona.get("top_drivers", [])[:5]:
                feature = item["feature"]
                st.markdown(
                    f"- {FEATURE_LABELS.get(feature, feature.replace('_', ' ').title())}"
                )
            st.write(
                "This result describes the model's response to a fictional profile. "
                "It does not describe whether this person will or will not return "
                "to hospital."
            )
