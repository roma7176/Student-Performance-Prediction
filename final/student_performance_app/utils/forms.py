"""The student-input form shared by the Regression and Classification pages."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .features import FEATURES, FORM_GROUPS


def _default(df: pd.DataFrame, name: str, spec: dict):
    if spec["kind"] == "select":
        return int(df[name].mode().iloc[0])
    return int(round(df[name].median()))


def student_form(df: pd.DataFrame, subject: str, prefix: str, include_grades: bool, submit_label: str):
    """
    Renders the form inside st.form (the page re-runs only when the button is pressed).
    Returns (submitted, values). Values hold the codes used by the cleaned CSV files.
    Defaults are the most common / median values of the selected subject's dataset.
    """
    values: dict = {}
    with st.form(f"{prefix}_{subject}_form"):
        groups = list(FORM_GROUPS)
        for title, names in groups:
            st.markdown(f"**{title}**")
            cols = st.columns(3)
            for i, name in enumerate(names):
                spec = FEATURES[name]
                key = f"{prefix}_{subject}_{name}"
                with cols[i % 3]:
                    if spec["kind"] == "select":
                        labels = list(spec["options"].keys())
                        code = _default(df, name, spec)
                        idx = list(spec["options"].values()).index(code) if code in spec["options"].values() else 0
                        choice = st.selectbox(spec["label"], labels, index=idx, key=key)
                        values[name] = spec["options"][choice]
                    else:
                        lo, hi = spec["min"], spec["max"]
                        if name == "absences":
                            hi = int(df[name].max())
                        default = min(max(_default(df, name, spec), lo), hi)
                        values[name] = st.slider(spec["label"], lo, hi, default, key=key, help=spec.get("help"))
        if include_grades:
            st.markdown("**Previous grades**")
            c1, c2, _ = st.columns(3)
            for col, name in zip((c1, c2), ("G1", "G2")):
                spec = FEATURES[name]
                with col:
                    values[name] = st.slider(spec["label"], 0, 20, min(max(_default(df, name, spec), 0), 20),
                                             key=f"{prefix}_{subject}_{name}")
        else:
            # Not used by the "without G1/G2" models; filled only so the raw row has every column.
            values["G1"], values["G2"] = int(df["G1"].median()), int(df["G2"].median())
        submitted = st.form_submit_button(submit_label)
    return submitted, values
