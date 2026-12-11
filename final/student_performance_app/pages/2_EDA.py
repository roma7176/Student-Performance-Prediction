import pandas as pd
import streamlit as st

from utils.config import SUBJECT_NAMES
from utils.data_loader import get_all
from utils.features import FEATURES
from utils.ui import callout, page_header, show_chart, show_df, show_table
from utils.visualizations import (corr_heatmap, grade_histogram, grade_period_lines, relationship_scatter,
                                  scatter_with_fit, studytime_box, studytime_means)

page_header("Exploratory Data Analysis",
            "How study time, absences and earlier grades relate to the final grade, for both subjects.")
data = get_all()


def strength(r: float) -> str:
    a = abs(r)
    for limit, word in [(0.1, "very weak"), (0.3, "weak"), (0.5, "moderate"), (0.7, "strong")]:
        if a < limit:
            return word
    return "very strong"


def side_by_side(builder):
    cols = st.columns(2, gap="medium")
    for col, subject in zip(cols, SUBJECT_NAMES):
        with col:
            builder(subject, data[subject])


tabs = st.tabs(["Final grades", "Study time", "Absences", "Previous grades", "Correlations", "Feature relationships", "Observations"])

# ------------------------------------------------------------------ final grades
with tabs[0]:
    side_by_side(lambda s, df: show_chart(grade_histogram(df, s, "G3")))
    rows = []
    for s, df in data.items():
        rows.append({"Subject": s, "Students": len(df), "Mean": df["G3"].mean(), "Median": df["G3"].median(),
                     "Std. dev.": df["G3"].std(), "Students with G3 = 0": int((df["G3"] == 0).sum()),
                     "% with G3 >= 10": (df["G3"] >= 10).mean() * 100})
    show_table(pd.DataFrame(rows), digits=2)
    st.markdown("**How the grade distribution moves from G1 to G3**")
    side_by_side(lambda s, df: show_chart(grade_period_lines(df, s)))

# ------------------------------------------------------------------ study time
with tabs[1]:
    side_by_side(lambda s, df: show_chart(studytime_means(df, s)))
    side_by_side(lambda s, df: show_chart(studytime_box(df, s)))
    rows = []
    for s, df in data.items():
        g = df.groupby("studytime")["G3"].agg(["count", "mean", "median"]).reset_index()
        g.insert(0, "Subject", s)
        rows.append(g.rename(columns={"studytime": "Study time", "count": "Students", "mean": "Mean G3", "median": "Median G3"}))
    show_table(pd.concat(rows), digits=2)
    callout("Study time is a category from 1 (under 2 hours a week) to 4 (over 10 hours). Wide error bars mean few students "
            "in that category, so read small categories with care.")

# ------------------------------------------------------------------ absences
with tabs[2]:
    side_by_side(lambda s, df: show_chart(scatter_with_fit(df, "absences", "G3", s, title=f"{s}: absences vs final grade")))
    bins, labels = [-1, 0, 5, 10, 20, float("inf")], ["0", "1-5", "6-10", "11-20", ">20"]
    rows = []
    for s, df in data.items():
        grp = pd.cut(df["absences"], bins=bins, labels=labels)
        g = df.groupby(grp, observed=False)["G3"].agg(["count", "mean", "median"]).reset_index()
        g.insert(0, "Subject", s)
        rows.append(g.rename(columns={"absences": "Absences", "count": "Students", "mean": "Mean G3", "median": "Median G3"}))
    show_table(pd.concat(rows), digits=2)

# ------------------------------------------------------------------ previous grades
with tabs[3]:
    side_by_side(lambda s, df: show_chart(corr_heatmap(df, ["G1", "G2", "G3"], f"{s}: G1, G2, G3", height=330)))
    side_by_side(lambda s, df: show_chart(scatter_with_fit(df, "G1", "G3", s, title=f"{s}: G1 vs G3")))
    side_by_side(lambda s, df: show_chart(scatter_with_fit(df, "G2", "G3", s, title=f"{s}: G2 vs G3")))
    avg = pd.DataFrame({s: df[["G1", "G2", "G3"]].mean() for s, df in data.items()}).T.reset_index(names="Subject")
    show_table(avg, digits=2)

# ------------------------------------------------------------------ correlations
with tabs[4]:
    five = ["studytime", "absences", "G1", "G2", "G3"]
    side_by_side(lambda s, df: show_chart(corr_heatmap(df, five, f"{s}: analysis variables")))
    st.markdown("**All columns**")
    subject = st.radio("Dataset", SUBJECT_NAMES, horizontal=True, key="eda_corr_subject")
    show_chart(corr_heatmap(data[subject], list(data[subject].columns), f"{subject}: all 33 columns", height=720))
    st.caption("Mjob, Fjob, reason and guardian are nominal categories stored as codes, so their correlations are not meaningful.")

# ------------------------------------------------------------------ feature relationships
with tabs[5]:
    subject = st.radio("Dataset", SUBJECT_NAMES, horizontal=True, key="eda_rel_subject")
    df = data[subject]
    cols = list(df.columns)
    r1, r2, r3 = st.columns(3)
    with r1:
        x = st.selectbox("X axis", cols, index=cols.index("studytime"), format_func=lambda c: FEATURES[c]["label"])
    with r2:
        y = st.selectbox("Y axis", cols, index=cols.index("G3"), format_func=lambda c: FEATURES[c]["label"])
    with r3:
        color = st.selectbox("Colour by", ["None"] + cols, index=0,
                             format_func=lambda c: c if c == "None" else FEATURES[c]["label"])
    show_chart(relationship_scatter(df, x, y, None if color == "None" else color, subject))
    st.caption(f"Pearson correlation between {x} and {y}: {df[x].corr(df[y]):.3f}. Small jitter is added to integer scales so points do not overlap.")

# ------------------------------------------------------------------ observations
with tabs[6]:
    st.caption("Generated from the data, as in the notebook, so the text always matches the numbers. Correlation shows association, not causation.")
    for s, df in data.items():
        corr = df[["studytime", "absences", "G1", "G2", "G3"]].corr()["G3"]
        by_study = df.groupby("studytime")["G3"].mean()
        zero = df[df["G3"] == 0]
        better = "G2" if corr["G2"] > corr["G1"] else "G1"
        st.markdown(f"#### {s} ({len(df)} students)")
        st.markdown(
            f"- **Final grade:** mean {df['G3'].mean():.2f}, median {df['G3'].median():.1f}; {(df['G3'] >= 10).mean() * 100:.1f}% have G3 of 10 or more and {len(zero)} students have G3 = 0.\n"
            f"- **Study time:** mean G3 goes from {by_study.iloc[0]:.2f} (category {by_study.index[0]}) to {by_study.iloc[-1]:.2f} (category {by_study.index[-1]}); correlation with G3 is {corr['studytime']:.3f} ({strength(corr['studytime'])}).\n"
            f"- **Absences:** correlation with G3 is {corr['absences']:.3f} ({strength(corr['absences'])}). Students with G3 = 0 average {zero['absences'].mean():.1f} absences against {df[df['G3'] > 0]['absences'].mean():.1f} for the rest.\n"
            f"- **Previous grades:** G1-G3 correlation {corr['G1']:.3f} ({strength(corr['G1'])}), G2-G3 correlation {corr['G2']:.3f} ({strength(corr['G2'])}); {better} is the closer predictor of the final grade.")
