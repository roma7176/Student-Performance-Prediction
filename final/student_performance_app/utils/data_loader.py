"""Cached data access for the Streamlit pages."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from . import ml_core
from .config import SUBJECT_NAMES
from .features import FEATURES


@st.cache_data(show_spinner=False)
def get_data(subject: str) -> pd.DataFrame:
    return ml_core.load_raw(subject)


@st.cache_data(show_spinner=False)
def get_all() -> dict:
    return {s: ml_core.load_raw(s) for s in SUBJECT_NAMES}


@st.cache_data(show_spinner=False)
def column_info(subject: str) -> pd.DataFrame:
    df = get_data(subject)
    rows = []
    for col in df.columns:
        rows.append({"Column": col, "Meaning": FEATURES[col]["meaning"], "Type": str(df[col].dtype),
                     "Unique values": int(df[col].nunique()), "Min": df[col].min(), "Max": df[col].max(),
                     "Missing": int(df[col].isna().sum())})
    return pd.DataFrame(rows)
