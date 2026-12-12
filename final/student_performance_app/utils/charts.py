"""Plotly charts used by the app. Only the presentation palette is used."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .config import (BLUE_GRAY, BORDER, CLASS_COLORS, GOLD, IVORY, NAVY, TEAL, TEAL_DARK, TEXT, TEXT_MUTED, WHITE)

FONT = "Inter, 'Segoe UI', system-ui, sans-serif"
GRID = BORDER


def _rgba(hex_color: str, alpha: float) -> str:
    """The palette colour with transparency, so no colour value is written twice."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


# Chart palette, in the order it is used: deep navy, dark teal, muted teal, muted gold, soft blue-gray.
# Single-series charts use TEAL; two-category charts use TEAL and GOLD so they stay easy to tell apart.
COLORWAY = [NAVY, TEAL_DARK, TEAL, GOLD, BLUE_GRAY]
CLUSTER_COLORS = [TEAL, GOLD, BLUE_GRAY, NAVY, TEAL_DARK]
SUBJECT_COLORS = {"Mathematics": TEAL, "Portuguese": GOLD}


def style(fig: go.Figure, height: int = 380, title: str | None = None,
          xtitle: str | None = None, ytitle: str | None = None, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height, colorway=COLORWAY,
        font=dict(family=FONT, color=TEXT_MUTED, size=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=12, r=12, t=56 if title else 24, b=12),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hoverlabel=dict(bgcolor=NAVY, bordercolor=TEAL_DARK, font=dict(color=IVORY, family=FONT)),
    )
    if title:
        fig.update_layout(title=dict(text=title, x=0.01, xanchor="left",
                                     font=dict(family="Fraunces, Georgia, serif", size=18, color=TEXT)))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, title_text=xtitle,
                     title_font=dict(color=TEXT_MUTED), tickfont=dict(color=TEXT_MUTED))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, title_text=ytitle,
                     title_font=dict(color=TEXT_MUTED), tickfont=dict(color=TEXT_MUTED))
    return fig


def grade_histogram(df: pd.DataFrame, subject: str, col: str = "G3", height: int = 360) -> go.Figure:
    counts = df[col].value_counts().reindex(range(0, 21), fill_value=0)
    fig = go.Figure(go.Bar(x=counts.index, y=counts.values, marker_color=SUBJECT_COLORS.get(subject, TEAL),
                           hovertemplate="Grade %{x}<br>Students: %{y}<extra></extra>"))
    fig.update_layout(bargap=0.1)
    fig.update_xaxes(dtick=1)
    return style(fig, height, f"{subject}: distribution of {col}", f"{col} (0-20)", "Number of students", legend=False)


def studytime_box(df: pd.DataFrame, subject: str, height: int = 340) -> go.Figure:
    fig = go.Figure()
    for k in sorted(df["studytime"].unique()):
        fig.add_trace(go.Box(y=df.loc[df["studytime"] == k, "G3"], name=str(k), marker_color=TEAL,
                             line=dict(color=TEAL_DARK, width=1.2), fillcolor=_rgba(TEAL, 0.40)))
    return style(fig, height, f"{subject}: G3 by study time", "Study time category (1-4)", "Final grade (G3)", legend=False)


def scatter_with_fit(df: pd.DataFrame, x: str, y: str, subject: str, height: int = 360, title: str | None = None) -> go.Figure:
    fig = go.Figure(go.Scatter(x=df[x], y=df[y], mode="markers", name="Students",
                               marker=dict(color=TEAL, size=7, opacity=0.5, line=dict(width=0)),
                               hovertemplate=f"{x}: %{{x}}<br>{y}: %{{y}}<extra></extra>"))
    if df[x].nunique() > 1:
        z = np.polyfit(df[x], df[y], 1)
        xs = np.linspace(df[x].min(), df[x].max(), 100)
        fig.add_trace(go.Scatter(x=xs, y=np.poly1d(z)(xs), mode="lines", name="Linear fit", line=dict(color=NAVY, width=2.5)))
    return style(fig, height, title or f"{subject}: {x} vs {y}", x, y)


def importance_bar(series: pd.Series, title: str, top: int = 15, height: int | None = None) -> go.Figure:
    s = series.sort_values(ascending=False).head(top).sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=TEAL,
                           hovertemplate="%{y}<br>Importance: %{x:.3f}<extra></extra>"))
    return style(fig, height or 60 + 26 * len(s), title, "Importance", None, legend=False)


def actual_vs_predicted(y_true, y_pred, title: str, height: int = 380) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 20], y=[0, 20], mode="lines", name="Perfect prediction",
                             line=dict(color=GOLD, dash="dash", width=2)))
    fig.add_trace(go.Scatter(x=y_true, y=y_pred, mode="markers", name="Test students",
                             marker=dict(color=TEAL, size=8, opacity=0.65, line=dict(width=0)),
                             hovertemplate="Actual: %{x}<br>Predicted: %{y:.2f}<extra></extra>"))
    fig.update_xaxes(range=[-0.5, 20.5])
    fig.update_yaxes(range=[-0.5, 20.5])
    return style(fig, height, title, "Actual G3", "Predicted G3")


def confusion_fig(cm: np.ndarray, labels: list[str], title: str, height: int = 380) -> go.Figure:
    z = np.asarray(cm)
    top = max(int(z.max()), 1)
    fig = go.Figure(go.Heatmap(z=z, x=labels, y=labels, colorscale=[[0.0, WHITE], [1.0, TEAL_DARK]], showscale=False,
                               hovertemplate="Actual %{y}<br>Predicted %{x}<br>Students: %{z}<extra></extra>"))
    fig.update_layout(annotations=[
        dict(x=labels[j], y=labels[i], text=str(int(z[i][j])), showarrow=False,
             font=dict(size=18, family=FONT, color=WHITE if z[i][j] > 0.65 * top else NAVY))
        for i in range(len(labels)) for j in range(len(labels))])
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return style(fig, height, title, "Predicted class", "Actual class", legend=False)


def class_distribution(counts: pd.Series, title: str, height: int = 320) -> go.Figure:
    fig = go.Figure(go.Bar(x=list(counts.index), y=counts.values, marker_color=[CLASS_COLORS[c] for c in counts.index],
                           hovertemplate="%{x}<br>Students: %{y}<extra></extra>"))
    fig.update_layout(bargap=0.3)
    return style(fig, height, title, "Performance class", "Number of students", legend=False)


def cluster_scatter(coords: np.ndarray, labels, title: str, height: int = 420) -> go.Figure:
    labels = np.asarray(labels)
    fig = go.Figure()
    for i, c in enumerate(sorted(set(labels) - {-1})):
        m = labels == c
        fig.add_trace(go.Scatter(x=coords[m, 0], y=coords[m, 1], mode="markers", name=f"Cluster {c} ({m.sum()})",
                                 marker=dict(color=CLUSTER_COLORS[i % len(CLUSTER_COLORS)], size=8, opacity=0.8,
                                             line=dict(color=WHITE, width=0.5))))
    if (labels == -1).any():
        m = labels == -1
        fig.add_trace(go.Scatter(x=coords[m, 0], y=coords[m, 1], mode="markers", name=f"Noise ({m.sum()})",
                                 marker=dict(color=NAVY, size=7, symbol="x", opacity=0.9)))
    return style(fig, height, title, "PCA component 1", "PCA component 2")


def silhouette_sweep(km: pd.DataFrame, ag: pd.DataFrame, title: str, height: int = 340) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=km["K"], y=km["Silhouette"], mode="lines+markers", name="K-Means",
                             line=dict(color=TEAL, width=2.5), marker=dict(size=8)))
    fig.add_trace(go.Scatter(x=ag["K"], y=ag["Silhouette"], mode="lines+markers", name="Agglomerative (Ward)",
                             line=dict(color=GOLD, width=2.5), marker=dict(size=8)))
    fig.update_xaxes(dtick=1)
    return style(fig, height, title, "Number of clusters (K)", "Silhouette score")


def hero_distribution(mat: pd.DataFrame, por: pd.DataFrame, height: int = 300) -> go.Figure:
    """Final grade distribution of both subjects, drawn for the dark hero panel."""
    fig = go.Figure()
    for name, df, color in [("Mathematics", mat, BLUE_GRAY), ("Portuguese", por, GOLD)]:
        counts = df["G3"].value_counts().reindex(range(0, 21), fill_value=0)
        share = counts / counts.sum() * 100
        fig.add_trace(go.Scatter(x=share.index, y=share.values, name=name, mode="lines", fill="tozeroy",
                                 line=dict(color=color, width=2.5, shape="spline"),
                                 fillcolor=_rgba(color, 0.22),
                                 hovertemplate=name + "<br>G3 = %{x}<br>%{y:.1f}% of students<extra></extra>"))
    fig.update_layout(template="plotly_white", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT, color=IVORY, size=12), margin=dict(l=8, r=8, t=8, b=8),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(color=IVORY)),
                      hoverlabel=dict(bgcolor=IVORY, bordercolor=IVORY, font=dict(color=NAVY, family=FONT)))
    fig.update_xaxes(title_text="Final grade (G3)", showgrid=False, linecolor=_rgba(IVORY, 0.35),
                     tickfont=dict(color=IVORY), title_font=dict(color=IVORY), dtick=2)
    fig.update_yaxes(title_text="% of students", gridcolor=_rgba(IVORY, 0.12), zeroline=False,
                     tickfont=dict(color=IVORY), title_font=dict(color=IVORY))
    return fig
