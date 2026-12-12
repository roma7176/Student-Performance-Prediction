"""Small UI helpers shared by all pages: CSS, cards, tables, charts."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from .config import ASSETS_DIR

# (file, title, icon) of every page. app.py registers them and the sidebar lists them.
PAGES = [
    ("pages/0_Home.py", "Home", ":material/home:"),
    ("pages/1_Dataset_and_EDA.py", "Dataset & EDA", ":material/monitoring:"),
    ("pages/2_Regression.py", "Regression", ":material/trending_up:"),
    ("pages/3_Classification.py", "Classification", ":material/category:"),
    ("pages/4_Clustering.py", "Clustering", ":material/bubble_chart:"),
]


def inject_css() -> None:
    css = (ASSETS_DIR / "style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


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


def show_table(df: pd.DataFrame, digits: int = 3, **kwargs) -> None:
    """Shows a dataframe full width, with numbers rounded and without the row index."""
    df = df.round(digits)
    if _streamlit_has_stretch():
        st.dataframe(df, width="stretch", hide_index=True, **kwargs)
    else:
        st.dataframe(df, use_container_width=True, hide_index=True, **kwargs)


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
    st.markdown(f'<div class="callout steel"><strong>Finding.</strong> {text}</div>', unsafe_allow_html=True)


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
