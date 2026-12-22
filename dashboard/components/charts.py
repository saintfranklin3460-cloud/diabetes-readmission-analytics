"""Plotly chart builders for the stakeholder dashboard."""

from __future__ import annotations

import plotly.graph_objects as go

from dashboard.components.theme import COLOURBLIND_PALETTE


def decile_chart(
    deciles,
    overall_rate: float,
) -> go.Figure:
    """Build an observed readmission-rate chart by risk decile."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=[str(row["decile"]) for _, row in deciles.iterrows()],
            y=[float(row["observed_readmission_rate"]) * 100 for _, row in deciles.iterrows()],
            text=[
                f"n={int(row['n'])}" if str(row["n"]).isdigit() else "n suppressed"
                for _, row in deciles.iterrows()
            ],
            textposition="outside",
            marker_color=COLOURBLIND_PALETTE[0],
            name="Observed readmission rate",
        )
    )
    fig.add_hline(
        y=overall_rate * 100,
        line_dash="dash",
        line_color=COLOURBLIND_PALETTE[1],
        annotation_text="Overall test rate",
        annotation_position="top right",
    )
    fig.update_layout(
        title="Higher risk deciles show the observed readmission rate",
        xaxis_title="Risk decile",
        yaxis_title="Observed readmission rate (%)",
        yaxis=dict(rangemode="tozero"),
        template="plotly_white",
        legend=dict(orientation="h"),
        height=460,
    )
    fig.update_yaxes(ticksuffix="%")
    return fig


def baseline_chart(model_metrics: dict) -> go.Figure:
    """Compare held-out champion results with simple baselines."""
    test_metrics = model_metrics["test_metrics"]
    rows = [
        ("Champion", test_metrics["roc_auc"], test_metrics["recall"]),
    ]
    for baseline in model_metrics["test_baselines"]:
        rows.append(
            (
                baseline["model"].replace("_", " ").title(),
                baseline["roc_auc"],
                baseline["recall"],
            )
        )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="ROC-AUC",
            x=[row[0] for row in rows],
            y=[row[1] for row in rows],
            marker_color=COLOURBLIND_PALETTE[0],
        )
    )
    fig.add_trace(
        go.Bar(
            name="Recall",
            x=[row[0] for row in rows],
            y=[row[2] for row in rows],
            marker_color=COLOURBLIND_PALETTE[2],
        )
    )
    fig.update_layout(
        title="Champion discrimination and recall compared with baselines",
        yaxis=dict(title="Score", range=[0, 1]),
        template="plotly_white",
        barmode="group",
        height=420,
        legend=dict(orientation="h"),
    )
    return fig


def horizontal_contribution_chart(
    labels: list[str],
    values: list[float],
    title: str,
) -> go.Figure:
    """Build a horizontal chart of model contributions or importance."""
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=COLOURBLIND_PALETTE[0],
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Contribution",
        yaxis=dict(autorange="reversed"),
        template="plotly_white",
        height=420,
        margin=dict(l=180),
    )
    return fig


def fairness_group_chart(
    frame,
    metric: str,
    title: str,
    overall_line: float | None = None,
) -> go.Figure:
    """Build one group comparison chart with a common 0-to-1 scale."""
    labels = [str(value) for value in frame["group"]]
    values = [float(value) for value in frame[metric]]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=COLOURBLIND_PALETTE[0],
            text=[f"{value:.1%}" for value in values],
            textposition="outside",
        )
    )
    if overall_line is not None:
        fig.add_hline(
            y=overall_line,
            line_dash="dash",
            line_color=COLOURBLIND_PALETTE[1],
            annotation_text="Overall",
        )
    fig.update_layout(
        title=title,
        xaxis_title="Group",
        yaxis=dict(title="Rate", range=[0, 1], ticksuffix="%"),
        template="plotly_white",
        height=430,
    )
    fig.update_yaxes(tickformat=".0%")
    return fig
