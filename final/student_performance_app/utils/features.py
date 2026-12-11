"""Description of the input columns (meaning and widget options) and the student input form."""
from __future__ import annotations

import pandas as pd
import streamlit as st

YES_NO = {"No": 0, "Yes": 1}
EDU = {"0 - None": 0, "1 - Primary (up to 4th grade)": 1, "2 - 5th to 9th grade": 2,
       "3 - Secondary": 3, "4 - Higher education": 4}
JOBS = {"At home": 0, "Health": 1, "Other": 2, "Services": 3, "Teacher": 4}

# kind: "select" (label -> code) or "slider" (integer range; bounds may be refined from the data)
FEATURES = {
    "school": dict(label="School", kind="select", options={"Gabriel Pereira (GP)": 0, "Mousinho da Silveira (MS)": 1},
                   meaning="Student's school"),
    "sex": dict(label="Sex", kind="select", options={"Female": 0, "Male": 1}, meaning="Sex"),
    "age": dict(label="Age", kind="slider", min=15, max=22, meaning="Age (15 to 22)"),
    "address": dict(label="Home address", kind="select", options={"Rural": 0, "Urban": 1},
                    meaning="Home address type"),
    "famsize": dict(label="Family size", kind="select", options={"More than 3": 0, "3 or fewer": 1},
                    meaning="Family size (GT3 = more than 3, LE3 = 3 or fewer)"),
    "Pstatus": dict(label="Parents' status", kind="select", options={"Living apart": 0, "Living together": 1},
                    meaning="Parents' cohabitation status"),
    "Medu": dict(label="Mother's education", kind="select", options=EDU, meaning="Mother's education (0 to 4)"),
    "Fedu": dict(label="Father's education", kind="select", options=EDU, meaning="Father's education (0 to 4)"),
    "Mjob": dict(label="Mother's job", kind="select", options=JOBS, meaning="Mother's job (nominal category)"),
    "Fjob": dict(label="Father's job", kind="select", options=JOBS, meaning="Father's job (nominal category)"),
    "reason": dict(label="Reason for choosing the school", kind="select",
                   options={"Course": 0, "Close to home": 1, "Other": 2, "Reputation": 3},
                   meaning="Reason for choosing this school (nominal category)"),
    "guardian": dict(label="Guardian", kind="select", options={"Father": 0, "Mother": 1, "Other": 2},
                     meaning="Student's guardian (nominal category)"),
    "traveltime": dict(label="Travel time to school", kind="select",
                       options={"Under 15 min": 1, "15 to 30 min": 2, "30 min to 1 hour": 3, "Over 1 hour": 4},
                       meaning="Home to school travel time (1 to 4)"),
    "studytime": dict(label="Weekly study time", kind="select",
                      options={"Under 2 hours": 1, "2 to 5 hours": 2, "5 to 10 hours": 3, "Over 10 hours": 4},
                      meaning="Weekly study time (1 to 4)"),
    "failures": dict(label="Past class failures", kind="slider", min=0, max=3,
                     meaning="Past class failures (0 to 3, where 3 means 3 or more)"),
    "schoolsup": dict(label="Extra school support", kind="select", options=YES_NO, meaning="Extra educational support from school"),
    "famsup": dict(label="Family educational support", kind="select", options=YES_NO, meaning="Family educational support"),
    "paid": dict(label="Paid extra classes", kind="select", options=YES_NO, meaning="Extra paid classes in the subject"),
    "activities": dict(label="Extra-curricular activities", kind="select", options=YES_NO, meaning="Extra-curricular activities"),
    "nursery": dict(label="Attended nursery school", kind="select", options=YES_NO, meaning="Attended nursery school"),
    "higher": dict(label="Wants higher education", kind="select", options=YES_NO, meaning="Wants to take higher education"),
    "internet": dict(label="Internet at home", kind="select", options=YES_NO, meaning="Internet access at home"),
    "romantic": dict(label="In a relationship", kind="select", options=YES_NO, meaning="In a romantic relationship"),
    "famrel": dict(label="Family relationships", kind="slider", min=1, max=5, help="1 = very bad, 5 = excellent",
                   meaning="Quality of family relationships (1 to 5)"),
    "freetime": dict(label="Free time after school", kind="slider", min=1, max=5, help="1 = very low, 5 = very high",
                     meaning="Free time after school (1 to 5)"),
    "goout": dict(label="Going out with friends", kind="slider", min=1, max=5, help="1 = very low, 5 = very high",
                  meaning="Going out with friends (1 to 5)"),
    "Dalc": dict(label="Workday alcohol use", kind="slider", min=1, max=5, help="1 = very low, 5 = very high",
                 meaning="Workday alcohol consumption (1 to 5)"),
    "Walc": dict(label="Weekend alcohol use", kind="slider", min=1, max=5, help="1 = very low, 5 = very high",
                 meaning="Weekend alcohol consumption (1 to 5)"),
    "health": dict(label="Health status", kind="slider", min=1, max=5, help="1 = very bad, 5 = very good",
                   meaning="Current health status (1 to 5)"),
    "absences": dict(label="Absences", kind="slider", min=0, max=93, meaning="Number of school absences"),
    "G1": dict(label="First-period grade (G1)", kind="slider", min=0, max=20, meaning="First-period grade (0 to 20)"),
    "G2": dict(label="Second-period grade (G2)", kind="slider", min=0, max=20, meaning="Second-period grade (0 to 20)"),
    "G3": dict(label="Final grade (G3)", kind="slider", min=0, max=20, meaning="Final grade (0 to 20), the prediction target"),
}

# Order and grouping of the input form
FORM_GROUPS = [
    ("Student", ["school", "sex", "age", "address", "famsize", "Pstatus", "guardian", "reason"]),
    ("Family", ["Medu", "Fedu", "Mjob", "Fjob", "famrel"]),
    ("Study habits", ["studytime", "traveltime", "failures", "absences", "schoolsup", "famsup",
                      "paid", "activities", "higher", "nursery", "internet"]),
    ("Daily life", ["romantic", "freetime", "goout", "Dalc", "Walc", "health"]),
]
GRADE_FIELDS = ["G1", "G2"]
RAW_FEATURES = [c for groups in FORM_GROUPS for c in groups[1]] + GRADE_FIELDS


def pretty(col: str) -> str:
    """Readable name for a model column (handles one-hot columns such as Mjob_3)."""
    if col in FEATURES:
        return FEATURES[col]["label"]
    base, _, code = col.partition("_")
    if base in FEATURES and FEATURES[base]["kind"] == "select" and code.isdigit():
        inv = {v: k for k, v in FEATURES[base]["options"].items()}
        return f"{FEATURES[base]['label']}: {inv.get(int(code), code)}"
    return col


# ---------------------------------------------------------------- the input form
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
