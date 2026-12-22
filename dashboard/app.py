"""Streamlit entrypoint for the stakeholder dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from dashboard.components.loaders import load_json  # noqa: E402
from dashboard.views import (  # noqa: E402
    drivers,
    examples,
    fairness,
    limitations,
    model_results,
    overview,
    technical_appendix,
    what_if,
)


st.set_page_config(
    page_title="30-Day Readmission Risk Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page(overview.render, title="Overview", icon=":material/home:", url_path="overview"),
    st.Page(model_results.render, title="Model Results", icon=":material/analytics:", url_path="model-results"),
    st.Page(drivers.render, title="What Drives Predictions", icon=":material/insights:", url_path="drivers"),
    st.Page(what_if.render, title="What-If Explorer", icon=":material/tune:", url_path="what-if"),
    st.Page(examples.render, title="Example Predictions", icon=":material/groups:", url_path="examples"),
    st.Page(fairness.render, title="Fairness & Ethics", icon=":material/balance:", url_path="fairness"),
    st.Page(limitations.render, title="Limitations & Transparency", icon=":material/info:", url_path="limitations"),
    st.Page(technical_appendix.render, title="Technical Appendix", icon=":material/menu_book:", url_path="technical-appendix"),
]

metrics = load_json("model_metrics.json")
manifest = load_json("assets_manifest.json")

with st.sidebar:
    st.caption("Dashboard status")
    st.write(
        f"Model version: {metrics.get('model_version', 'unavailable')}"
    )
    if manifest:
        st.write(
            f"Build date: {manifest.get('build_timestamp_utc', 'unavailable')[:10]}"
        )
    else:
        st.write("Build date: unavailable")
    st.caption(
        "Research prototype. Not for clinical use. Decision support only; "
        "human review required."
    )

navigation = st.navigation(pages)
navigation.run()
