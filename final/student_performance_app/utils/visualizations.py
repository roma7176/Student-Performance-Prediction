"""Plotly figure builders. Only the presentation palette is used."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .config import (CLASS_COLORS, CLASS_NAMES, LAVENDER, NAVY, OFF_WHITE, SLATE,
                     SOFT_BLUE, STEEL, WHITE)

FONT = "Inter, 'Segoe UI', system-ui, sans-serif"
GRID = "rgba(80,105,141,0.15)"
COLORWAY = [STEEL, NAVY, SOFT_BLUE, LAVENDER, SLATE]
CLUSTER_COLORS = [STEEL, LAVENDER, SOFT_BLUE, SLATE, NAVY]
SUBJECT_COLORS = {"Mathematics": STEEL, "Portuguese": LAVENDER}


def style(fig: go.Figure, height: int = 380, title: str | None = None,
          xtitle: str | None = None, ytitle: str | None = None, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height, colorway=COLORWAY,
        font=dict(family=FONT, color=SLATE, size=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=12, r=12, t=56 if title else 24, b=12),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hoverlabel=dict(bgcolor=NAVY, font=dict(color=WHITE, family=FONT)),
    )
    if title:
        fig.update_layout(title=dict(text=title, x=0.01, xanchor="left",
                                     font=dict(family="Fraunces, Georgia, serif", size=18, color=NAVY)))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, title_text=xtitle,
                     title_font=dict(color=SLATE), tickfont=dict(color=SLATE))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, title_text=ytitle,
                     title_font=dict(color=SLATE), tickfont=dict(color=SLATE))
    return fig


# ---------------------------------------------------------------- distributions
def count_bars(series: pd.Series, title: str, xtitle: str, color: str = STEEL, height: int = 340) -> go.Figure:
    counts = series.value_counts().sort_index()
    fig = go.Figure(go.Bar(x=counts.index.astype(str) if counts.index.dtype == object else counts.index,
                           y=counts.values, marker_color=color,
                           hovertemplate=f"{xtitle}: %{{x}}<br>Students: %{{y}}<extra></extra>"))
    fig.update_layout(bargap=0.15)
    return style(fig, height, title, xtitle, "Number of students", legend=False)


def grade_histogram(df: pd.DataFrame, subject: str, col: str = "G3", height: int = 360) -> go.Figure:
    counts = df[col].value_counts().reindex(range(0, 21), fill_value=0)
    fig = go.Figure(go.Bar(x=counts.index, y=counts.values, marker_color=SUBJECT_COLORS.get(subject, STEEL),
                           hovertemplate="Grade %{x}<br>Students: %{y}<extra></extra>"))
    fig.update_layout(bargap=0.1)
    fig.update_xaxes(dtick=1)
    return style(fig, height, f"{subject}: distribution of {col}", f"{col} (0-20)", "Number of students", legend=False)


def grade_period_lines(df: pd.DataFrame, subject: str, height: int = 340) -> go.Figure:
    fig = go.Figure()
    for col, color in zip(["G1", "G2", "G3"], [LAVENDER, SOFT_BLUE, NAVY]):
        hist, edges = np.histogram(df[col], bins=range(0, 22), density=True)
        fig.add_trace(go.Scatter(x=edges[:-1], y=hist, name=col, mode="lines", line=dict(color=color, width=2.5, shape="hvh")))
    fig.update_xaxes(dtick=2)
    return style(fig, height, f"{subject}: G1, G2 and G3", "Grade (0-20)", "Share of students")


def numeric_hist(series: pd.Series, title: str, xtitle: str, bins: int = 20, height: int = 320) -> go.Figure:
    fig = go.Figure(go.Histogram(x=series, nbinsx=bins, marker_color=STEEL,
                                 hovertemplate=f"{xtitle}: %{{x}}<br>Students: %{{y}}<extra></extra>"))
    fig.update_layout(bargap=0.08)
    return style(fig, height, title, xtitle, "Number of students", legend=False)


# ---------------------------------------------------------------- EDA
def studytime_means(df: pd.DataFrame, subject: str, height: int = 340) -> go.Figure:
    g = df.groupby("studytime")["G3"]
    means, sem = g.mean(), g.sem().fillna(0)
    fig = go.Figure(go.Bar(x=means.index.astype(str), y=means.values, marker_color=SUBJECT_COLORS.get(subject, STEEL),
                           error_y=dict(type="data", array=1.96 * sem.values, color=NAVY, thickness=1.5, width=5),
                           customdata=g.count().values,
                           hovertemplate="Study time %{x}<br>Mean G3: %{y:.2f}<br>Students: %{customdata}<extra></extra>"))
    return style(fig, height, f"{subject}: mean G3 by study time (95% CI)", "Study time category (1-4)", "Mean final grade", legend=False)


def studytime_box(df: pd.DataFrame, subject: str, height: int = 340) -> go.Figure:
    fig = go.Figure()
    for k in sorted(df["studytime"].unique()):
        fig.add_trace(go.Box(y=df.loc[df["studytime"] == k, "G3"], name=str(k), marker_color=STEEL,
                             line=dict(color=NAVY, width=1.2), fillcolor="rgba(78,122,177,0.45)"))
    return style(fig, height, f"{subject}: G3 by study time", "Study time category (1-4)", "Final grade (G3)", legend=False)


def scatter_with_fit(df: pd.DataFrame, x: str, y: str, subject: str, height: int = 360, title: str | None = None) -> go.Figure:
    fig = go.Figure(go.Scatter(x=df[x], y=df[y], mode="markers", name="Students",
                               marker=dict(color=STEEL, size=7, opacity=0.5, line=dict(width=0)),
                               hovertemplate=f"{x}: %{{x}}<br>{y}: %{{y}}<extra></extra>"))
    if df[x].nunique() > 1:
        z = np.polyfit(df[x], df[y], 1)
        xs = np.linspace(df[x].min(), df[x].max(), 100)
        fig.add_trace(go.Scatter(x=xs, y=np.poly1d(z)(xs), mode="lines", name="Linear fit", line=dict(color=NAVY, width=2.5)))
    return style(fig, height, title or f"{subject}: {x} vs {y}", x, y)


def corr_heatmap(df: pd.DataFrame, cols: list[str], title: str, height: int = 430) -> go.Figure:
    corr = df[cols].corr()
    z = corr.values
    fig = go.Figure(go.Heatmap(z=z, x=cols, y=cols, zmin=-1, zmax=1,
                               colorscale=[[0.0, LAVENDER], [0.5, WHITE], [1.0, STEEL]],
                               colorbar=dict(title=dict(text="r"), thickness=12, outlinewidth=0),
                               hovertemplate="%{y} vs %{x}<br>r = %{z:.2f}<extra></extra>"))
    if len(cols) <= 12:
        fig.update_layout(annotations=[
            dict(x=cols[j], y=cols[i], text=f"{z[i][j]:.2f}", showarrow=False,
                 font=dict(size=11, family=FONT, color=WHITE if abs(z[i][j]) > 0.6 else NAVY))
            for i in range(len(cols)) for j in range(len(cols))])
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, tickangle=-45 if len(cols) > 8 else 0)
    return style(fig, height, title, legend=False)


def importance_bar(series: pd.Series, title: str, top: int = 15, height: int | None = None) -> go.Figure:
    s = series.sort_values(ascending=False).head(top).sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=STEEL,
                           hovertemplate="%{y}<br>Importance: %{x:.3f}<extra></extra>"))
    return style(fig, height or 60 + 26 * len(s), title, "Importance", None, legend=False)


def contribution_bar(series: pd.Series, title: str, height: int | None = None) -> go.Figure:
    s = series.iloc[::-1]
    colors = [STEEL if v >= 0 else LAVENDER for v in s.values]
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=colors,
                           hovertemplate="%{y}<br>%{x:+.2f} grade points<extra></extra>"))
    return style(fig, height or 80 + 28 * len(s), title, "Effect on predicted G3 (grade points)", None, legend=False)


# ---------------------------------------------------------------- regression / classification
def actual_vs_predicted(y_true, y_pred, title: str, height: int = 380) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 20], y=[0, 20], mode="lines", name="Perfect prediction",
                             line=dict(color=SLATE, dash="dash", width=1.5)))
    fig.add_trace(go.Scatter(x=y_true, y=y_pred, mode="markers", name="Test students",
                             marker=dict(color=STEEL, size=8, opacity=0.65, line=dict(width=0)),
                             hovertemplate="Actual: %{x}<br>Predicted: %{y:.2f}<extra></extra>"))
    fig.update_xaxes(range=[-0.5, 20.5])
    fig.update_yaxes(range=[-0.5, 20.5])
    return style(fig, height, title, "Actual G3", "Predicted G3")


def confusion_fig(cm: np.ndarray, labels: list[str], title: str, height: int = 380) -> go.Figure:
    z = np.asarray(cm)
    top = max(int(z.max()), 1)
    fig = go.Figure(go.Heatmap(z=z, x=labels, y=labels, colorscale=[[0.0, WHITE], [1.0, STEEL]], showscale=False,
                               hovertemplate="Actual %{y}<br>Predicted %{x}<br>Students: %{z}<extra></extra>"))
    fig.update_layout(annotations=[
        dict(x=labels[j], y=labels[i], text=str(int(z[i][j])), showarrow=False,
             font=dict(size=18, family=FONT, color=WHITE if z[i][j] > 0.55 * top else NAVY))
        for i in range(len(labels)) for j in range(len(labels))])
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return style(fig, height, title, "Predicted class", "Actual class", legend=False)


def class_distribution(counts: pd.Series, title: str, height: int = 320) -> go.Figure:
    fig = go.Figure(go.Bar(x=list(counts.index), y=counts.values, marker_color=[CLASS_COLORS[c] for c in counts.index],
                           hovertemplate="%{x}<br>Students: %{y}<extra></extra>"))
    fig.update_layout(bargap=0.3)
    return style(fig, height, title, "Performance class", "Number of students", legend=False)


def probability_bar(proba: dict, height: int = 220) -> go.Figure:
    labels = CLASS_NAMES[::-1]
    fig = go.Figure(go.Bar(x=[proba[c] for c in labels], y=labels, orientation="h",
                           marker_color=[CLASS_COLORS[c] for c in labels],
                           text=[f"{proba[c]:.0%}" for c in labels], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    fig.update_xaxes(range=[0, 1.12], tickformat=".0%")
    return style(fig, height, "Model confidence per class", None, None, legend=False)


# ---------------------------------------------------------------- clustering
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
                             line=dict(color=STEEL, width=2.5), marker=dict(size=8)))
    fig.add_trace(go.Scatter(x=ag["K"], y=ag["Silhouette"], mode="lines+markers", name="Agglomerative (Ward)",
                             line=dict(color=LAVENDER, width=2.5), marker=dict(size=8)))
    fig.update_xaxes(dtick=1)
    return style(fig, height, title, "Number of clusters (K)", "Silhouette score")


def cluster_sizes(labels, title: str, height: int = 300) -> go.Figure:
    s = pd.Series(np.asarray(labels)).value_counts().sort_index()
    names = ["Noise" if i == -1 else f"Cluster {i}" for i in s.index]
    colors = [NAVY if i == -1 else CLUSTER_COLORS[int(i) % len(CLUSTER_COLORS)] for i in s.index]
    fig = go.Figure(go.Bar(x=names, y=s.values, marker_color=colors, hovertemplate="%{x}<br>Students: %{y}<extra></extra>"))
    fig.update_layout(bargap=0.35)
    return style(fig, height, title, None, "Students", legend=False)


# ---------------------------------------------------------------- comparisons
def grouped_bars(categories: list[str], series: dict[str, list[float]], title: str, ytitle: str,
                 height: int = 380, colors: list[str] | None = None, yrange: list[float] | None = None,
                 text_fmt: str = ".3f") -> go.Figure:
    colors = colors or [STEEL, LAVENDER, SOFT_BLUE, SLATE, NAVY]
    fig = go.Figure()
    for i, (name, vals) in enumerate(series.items()):
        fig.add_trace(go.Bar(x=categories, y=vals, name=name, marker_color=colors[i % len(colors)],
                             text=[("" if pd.isna(v) else format(v, text_fmt)) for v in vals], textposition="outside",
                             cliponaxis=False, textfont=dict(size=11, color=SLATE)))
    fig.update_layout(barmode="group", bargap=0.25)
    if yrange:
        fig.update_yaxes(range=yrange)
    return style(fig, height, title, None, ytitle)


def hero_distribution(mat: pd.DataFrame, por: pd.DataFrame, height: int = 300) -> go.Figure:
    """Final grade distribution of both subjects, drawn for the dark hero panel."""
    fig = go.Figure()
    for name, df, color in [("Mathematics", mat, SOFT_BLUE), ("Portuguese", por, LAVENDER)]:
        counts = df["G3"].value_counts().reindex(range(0, 21), fill_value=0)
        share = counts / counts.sum() * 100
        fig.add_trace(go.Scatter(x=share.index, y=share.values, name=name, mode="lines", fill="tozeroy",
                                 line=dict(color=color, width=2.5, shape="spline"),
                                 fillcolor="rgba(125,159,192,0.25)" if name == "Mathematics" else "rgba(206,181,212,0.25)",
                                 hovertemplate=name + "<br>G3 = %{x}<br>%{y:.1f}% of students<extra></extra>"))
    fig.update_layout(template="plotly_white", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT, color=OFF_WHITE, size=12), margin=dict(l=8, r=8, t=8, b=8),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(color=OFF_WHITE)),
                      hoverlabel=dict(bgcolor=WHITE, font=dict(color=NAVY, family=FONT)))
    fig.update_xaxes(title_text="Final grade (G3)", showgrid=False, linecolor="rgba(243,244,249,0.35)",
                     tickfont=dict(color=OFF_WHITE), title_font=dict(color=OFF_WHITE), dtick=2)
    fig.update_yaxes(title_text="% of students", gridcolor="rgba(243,244,249,0.12)", zeroline=False,
                     tickfont=dict(color=OFF_WHITE), title_font=dict(color=OFF_WHITE))
    return fig


def relationship_scatter(df: pd.DataFrame, x: str, y: str, color: str | None, subject: str, height: int = 430) -> go.Figure:
    """Scatter of any two columns with a little jitter (many columns are small integer scales)."""
    rng = np.random.default_rng(0)
    jx = rng.normal(0, 0.06, len(df)) if df[x].nunique() <= 25 else 0
    jy = rng.normal(0, 0.06, len(df)) if df[y].nunique() <= 25 else 0
    marker = dict(size=8, opacity=0.7, line=dict(color=WHITE, width=0.5))
    if color:
        marker.update(color=df[color], colorscale=[[0.0, LAVENDER], [1.0, NAVY]], showscale=True,
                      colorbar=dict(title=dict(text=color), thickness=12, outlinewidth=0))
    else:
        marker.update(color=STEEL)
    fig = go.Figure(go.Scatter(x=df[x] + jx, y=df[y] + jy, mode="markers", marker=marker,
                               customdata=np.stack([df[x], df[y]], axis=-1),
                               hovertemplate=f"{x}: %{{customdata[0]}}<br>{y}: %{{customdata[1]}}<extra></extra>"))
    return style(fig, height, f"{subject}: {x} vs {y}", x, y, legend=False)
