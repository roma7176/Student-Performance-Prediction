"""Small UI helpers shared by all pages: CSS, cards, tables, charts."""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import streamlit as st

from .config import ASSETS_DIR, CSS_PALETTE

# (file, title, icon) of every page. app.py registers them and the sidebar lists them.
PAGES = [
    ("pages/0_Home.py", "Home", ":material/home:"),
    ("pages/1_Dataset_and_EDA.py", "Dataset & EDA", ":material/monitoring:"),
    ("pages/2_Regression.py", "Regression", ":material/trending_up:"),
    ("pages/3_Classification.py", "Classification", ":material/category:"),
    ("pages/4_Clustering.py", "Clustering", ":material/bubble_chart:"),
]


def inject_css() -> None:
    """Loads assets/style.css. The colour variables (--navy, --teal, ...) come from utils/config.py, not from the CSS file."""
    variables = "".join(f"--{name}: {value};" for name, value in CSS_PALETTE.items())
    css = (ASSETS_DIR / "style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>:root{{{variables}}}\n{css}</style>", unsafe_allow_html=True)


def _streamlit_has_stretch() -> bool:
    """Newer Streamlit versions (1.50+) use width="stretch"; older ones use use_container_width=True."""
    try:
        major, minor = (int(x) for x in st.__version__.split(".")[:2])
        return (major, minor) >= (1, 50)
    except ValueError:
        return True


def show_chart(fig) -> None:
    config = {"displayModeBar": False}
    if _streamlit_has_stretch():
        st.plotly_chart(fig, width="stretch", config=config)
    else:
        st.plotly_chart(fig, use_container_width=True, config=config)


def _cell(value, digits: int) -> tuple[str, bool]:
    """Text of one table cell and whether it is a number (numbers are right-aligned)."""
    if isinstance(value, (bool, np.bool_)):
        return str(value), False
    if isinstance(value, (int, np.integer)):
        return str(int(value)), True
    if isinstance(value, (float, np.floating)):
        if pd.isna(value):
            return "n/a", True
        return (f"{value:.{digits}f}" if digits > 0 else f"{value:.0f}"), True
    if pd.isna(value):
        return "n/a", False
    text = str(value)
    try:                      # numbers that were already turned into text (for example the silhouette column)
        float(text)
        return text, True
    except ValueError:
        return text, False


def _is_numeric_text(column: pd.Series) -> bool:
    """True for a text column whose values are all numbers, such as '0.141' or 'n/a'."""
    values = column.astype(str)
    values = values[values != "n/a"]
    return len(values) > 0 and pd.to_numeric(values, errors="coerce").notna().all()


def show_table(df: pd.DataFrame, digits: int = 3, **kwargs) -> None:
    """Shows a dataframe full width as a dark table (see .ds-table in style.css), numbers rounded, without the row index."""
    df = df.round(digits)
    numeric = [pd.api.types.is_numeric_dtype(df[c]) or _is_numeric_text(df[c]) for c in df.columns]
    head = "".join(f'<th class="{"num" if n else ""}">{html.escape(str(c))}</th>' for c, n in zip(df.columns, numeric))
    body = ""
    for row in df.itertuples(index=False, name=None):
        cells = ""
        for value, is_num_col in zip(row, numeric):
            text, is_num = _cell(value, digits)
            cells += f'<td class="{"num" if is_num and is_num_col else ""}">{html.escape(text)}</td>'
        body += f"<tr>{cells}</tr>"
    st.markdown(f'<div class="ds-table-wrap"><table class="ds-table"><thead><tr>{head}</tr></thead>'
                f"<tbody>{body}</tbody></table></div>", unsafe_allow_html=True)


def page_header(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="page-header"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',
                unsafe_allow_html=True)


def stat_cards(items: list[tuple]) -> None:
    """items: (label, value) or (label, value, note)."""
    cards = ""
    for it in items:
        note = f'<div class="stat-note">{html.escape(str(it[2]))}</div>' if len(it) > 2 and it[2] else ""
        cards += (f'<div class="stat-card"><div class="stat-label">{html.escape(str(it[0]))}</div>'
                  f'<div class="stat-value">{html.escape(str(it[1]))}</div>{note}</div>')
    st.markdown(f'<div class="stat-grid">{cards}</div>', unsafe_allow_html=True)


def finding(text: str) -> None:
    """A fact calculated from the data."""
    st.markdown(f'<div class="callout callout-finding"><strong>Finding.</strong> {text}</div>', unsafe_allow_html=True)


def interpretation(text: str) -> None:
    """Our reading of the finding. It is an opinion, not something the data proves."""
    st.markdown(f'<div class="callout"><strong>Interpretation.</strong> {text}</div>', unsafe_allow_html=True)


def task_card(key: str, title: str, body: str, page: str, icon: str, tags: list[str] | None = None) -> None:
    """One card with its 'Open' link inside it. The container key lets style.css draw the card."""
    tag_html = "".join(f'<span class="tag">{html.escape(t)}</span>' for t in (tags or []))
    with st.container(key=f"card_{key}"):
        st.markdown(f'<h3>{html.escape(title)}</h3><p>{html.escape(body)}</p><div>{tag_html}</div>', unsafe_allow_html=True)
        st.page_link(page, label="Open", icon=icon)


def sidebar_nav() -> None:
    """Our own sidebar menu (needs Streamlit 1.46+; app.py falls back to the built-in menu otherwise)."""
    with st.sidebar:
        st.markdown('<div class="brand"><div class="brand-title">Student Performance Prediction</div>'
                    '<div class="brand-sub">Machine Learning-Based Academic Performance Analysis</div></div>',
                    unsafe_allow_html=True)
        for path, title, icon in PAGES:
            st.page_link(path, label=title, icon=icon)


def sidebar_note() -> None:
    with st.sidebar:
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown('<div class="side-note">UCI Student Performance data: Mathematics (395 students) '
                    'and Portuguese (649 students).</div>', unsafe_allow_html=True)


def fmt(x, digits: int = 3) -> str:
    return "n/a" if pd.isna(x) else f"{x:.{digits}f}"
