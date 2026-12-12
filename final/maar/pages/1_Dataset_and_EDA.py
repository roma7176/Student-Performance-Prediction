import pandas as pd
import streamlit as st

from utils.charts import grade_histogram, scatter_with_fit, studytime_box
from utils.config import SUBJECT_NAMES
from utils.features import FEATURES
from utils.loaders import get_data
from utils.ui import finding, interpretation, page_header, show_chart, show_table, stat_cards

page_header("Dataset & Exploratory Analysis", "What is in the data, and how grades relate to study time, absences and earlier grades.")

subject = st.radio("Dataset", SUBJECT_NAMES, horizontal=True)
df = get_data(subject)
corr = df[["studytime", "absences", "G1", "G2", "G3"]].corr()["G3"]   # correlation of each column with G3

tab_over, tab_g3, tab_study, tab_abs, tab_prev = st.tabs(
    ["Overview", "Final grades", "Study time", "Absences", "Previous grades"])

# ---------------------------------------------------------------- overview
with tab_over:
    stat_cards([("Students (rows)", f"{len(df)}"), ("Columns", f"{df.shape[1]}"),
                ("Missing values", f"{int(df.isna().sum().sum())}"), ("Duplicate rows", f"{int(df.duplicated().sum())}")])
    st.markdown("**First 10 rows**")
    show_table(df.head(10), digits=0)
    st.caption("These are the cleaned files from Part 1 of the notebook: text columns were converted to numbers "
               "(for example sex: F = 0, M = 1; yes/no: 0/1).")
    st.markdown("**Basic statistics of the main columns**")
    show_table(df[["age", "studytime", "absences", "G1", "G2", "G3"]].describe().T.reset_index(names="Column"), digits=2)
    with st.expander("What does each column mean?"):
        meaning = pd.DataFrame({"Column": df.columns, "Meaning": [FEATURES[c]["meaning"] for c in df.columns],
                                "Min": df.min().values, "Max": df.max().values})
        show_table(meaning, digits=0)

# ---------------------------------------------------------------- final grades
with tab_g3:
    show_chart(grade_histogram(df, subject, "G3"))
    finding(f"Mean final grade {df['G3'].mean():.2f}, median {df['G3'].median():.0f}. "
            f"{(df['G3'] >= 10).mean() * 100:.1f}% of students have G3 of 10 or more, and {(df['G3'] == 0).sum()} students have G3 = 0.")

# ---------------------------------------------------------------- study time
with tab_study:
    show_chart(studytime_box(df, subject))
    by_study = df.groupby("studytime")["G3"].agg(["count", "mean"]).reset_index()
    show_table(by_study.rename(columns={"studytime": "Study time (1-4)", "count": "Students", "mean": "Mean G3"}), digits=2)
    finding(f"The correlation between study time and G3 is {corr['studytime']:.3f}.")
    interpretation("Study time is a category from 1 (under 2 hours a week) to 4 (over 10 hours). A correlation this size means "
                   "the relationship is weak, and it does not prove that studying more causes higher grades.")

# ---------------------------------------------------------------- absences
with tab_abs:
    show_chart(scatter_with_fit(df, "absences", "G3", subject, title=f"{subject}: absences vs final grade"))
    zero, rest = df[df["G3"] == 0], df[df["G3"] > 0]
    finding(f"The correlation between absences and G3 is {corr['absences']:.3f}. Students with G3 = 0 have "
            f"{zero['absences'].mean():.1f} absences on average, against {rest['absences'].mean():.1f} for the other students.")
    interpretation("The data alone does not explain why students with a final grade of 0 have so few recorded absences, "
                   "so we report it as an observation and do not draw a conclusion from it.")

# ---------------------------------------------------------------- previous grades
with tab_prev:
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        show_chart(scatter_with_fit(df, "G1", "G3", subject, title="G1 vs G3"))
    with c2:
        show_chart(scatter_with_fit(df, "G2", "G3", subject, title="G2 vs G3"))
    finding(f"The correlation with the final grade is {corr['G1']:.3f} for G1 and {corr['G2']:.3f} for G2, "
            "much higher than for study time or absences.")
    interpretation("Students who did well in earlier periods usually do well at the end. This is why the regression and "
                   "classification models that use G1 and G2 are accurate, and why they depend on those grades being available.")
