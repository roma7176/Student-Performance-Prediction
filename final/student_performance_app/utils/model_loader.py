"""
The notebook does not save trained models, so the app re-trains them once per session
with the notebook's methodology (same CSV files, split, parameters and seed) and caches the result.
"""
from __future__ import annotations

import streamlit as st

from . import ml_core


@st.cache_resource(show_spinner="Training the notebook's models (about 10 seconds, first run only)...")
def get_artifacts() -> dict:
    return ml_core.build_artifacts()
