"""Cached loading, so pages open quickly. (Streamlit re-runs a page on every click.)"""
import streamlit as st

from . import ml_core
from .config import SUBJECT_NAMES


@st.cache_data(show_spinner=False)
def get_data(subject: str):
    """The cleaned CSV of one subject."""
    return ml_core.load_raw(subject)


@st.cache_data(show_spinner=False)
def get_all():
    return {s: ml_core.load_raw(s) for s in SUBJECT_NAMES}


@st.cache_resource(show_spinner="Training the notebook's models (about 10 seconds, first run only)...")
def get_models():
    """Our notebook does not save trained models, so we train them once here with the notebook's settings."""
    return ml_core.build_artifacts()
