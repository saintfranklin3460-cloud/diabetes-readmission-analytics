"""Interactive What-If scoring for synthetic profiles."""

from __future__ import annotations

import streamlit as st
import pandas as pd

from dashboard.components.charts import horizontal_contribution_chart
from dashboard.components.loaders import load_json
from dashboard.components.scoring import feature_defaults, score_profile
from dashboard.components.text import FEATURE_CONTEXT, FEATURE_LABELS


def render() -> None:
    """Render starting and changed synthetic profiles."""
    st.title("What-If Explorer")
    st.info(
        "This shows how the model responds to different inputs. "
        "It does not predict what would happen to a real patient."
    )

    defaults = feature_defaults()
    starting = {
        "number_inpatient": 0,
        "number_emergency": 0,
        "number_outpatient": 0,
        "time_in_hospital": 3,
        "num_medications": 14,
        "number_diagnoses": 8,
        "A1Cresult": "Unknown",
        "change": "No",
        "diabetesMed": "Yes",
        "diag_1_group": "circulatory",
        "age": "[50-60)",
    }

    key = "what_if_changed"
    if st.button("Reset"):
        st.session_state.pop(key, None)
        st.rerun()

    left, right = st.columns(2)
    changed = dict(starting)
    numeric_fields = [
        "number_inpatient", "number_emergency", "number_outpatient",
        "time_in_hospital", "num_medications", "number_diagnoses",
    ]
    categorical_fields = ["A1Cresult", "change", "diabetesMed", "diag_1_group", "age"]
    with left:
        st.subheader("Starting profile")
        for feature in numeric_fields:
            spec = defaults.get(feature, {})
            changed_value = st.number_input(
                f"{FEATURE_LABELS[feature]} — {FEATURE_CONTEXT[feature]}",
                min_value=float(spec.get("min", 0)),
                max_value=float(spec.get("max", 100)),
                value=float(starting[feature]),
                step=1.0,
                key=f"{key}_{feature}",
            )
            starting[feature] = int(changed_value)
        for feature in categorical_fields:
            if feature == "age":
                allowed = [f"[{n}-{n + 10})" for n in range(0, 100, 10)]
            else:
                allowed = defaults.get(feature, {}).get("allowed") or [starting[feature]]
            value = st.selectbox(
                f"{FEATURE_LABELS[feature]} — {FEATURE_CONTEXT[feature]}",
                allowed,
                index=allowed.index(starting[feature]) if starting[feature] in allowed else 0,
                key=f"{key}_{feature}",
            )
            starting[feature] = value

    with right:
        st.subheader("Changed profile")
        changed_profile = dict(starting)
        for feature in numeric_fields:
            spec = defaults.get(feature, {})
            changed_profile[feature] = st.number_input(
                f"{FEATURE_LABELS[feature]}",
                min_value=float(spec.get("min", 0)),
                max_value=float(spec.get("max", 100)),
                value=float(starting[feature]),
                step=1.0,
                key=f"changed_{feature}",
            )
        for feature in categorical_fields:
            if feature == "age":
                allowed = [f"[{n}-{n + 10})" for n in range(0, 100, 10)]
            else:
                allowed = defaults.get(feature, {}).get("allowed") or [starting[feature]]
            changed_profile[feature] = st.selectbox(
                f"{FEATURE_LABELS[feature]}",
                allowed,
                index=allowed.index(starting[feature]) if starting[feature] in allowed else 0,
                key=f"changed_{feature}",
            )

    starting_result = score_profile(starting)
    changed_result = score_profile(changed_profile)
    col1, col2, col3 = st.columns(3)
    col1.metric("Starting band", starting_result["band"].title())
    col1.metric("Starting percentile", f"{starting_result['percentile']:.1f}")
    col2.metric("Changed band", changed_result["band"].title())
    col2.metric("Changed percentile", f"{changed_result['percentile']:.1f}")
    col3.metric(
        "Score change",
        f"{changed_result['risk_score'] - starting_result['risk_score']:+.3f}",
    )

    movements = []
    for feature in numeric_fields + categorical_fields:
        if starting[feature] != changed_profile[feature]:
            movements.append(
                (
                    FEATURE_LABELS[feature],
                    float(changed_profile[feature] != starting[feature]),
                )
            )
    if movements:
        labels = [row[0] for row in movements]
        values = [row[1] for row in movements]
        st.plotly_chart(
            horizontal_contribution_chart(
                labels,
                values,
                "Inputs changed in the comparison",
            ),
            use_container_width=True,
        )
    else:
        st.caption("No inputs changed.")

    st.subheader("Module 4 API request")
    payload = score_profile(changed_profile)
    payload_frame = pd.DataFrame([changed_profile])
    st.json(payload_frame.to_dict(orient="records")[0])
