import streamlit as st

from utils.config import SUBJECT_NAMES
from utils.data_loader import column_info, get_data
from utils.features import FEATURES
from utils.ui import callout, page_header, show_chart, show_df, show_table, stat_cards
from utils.visualizations import count_bars, grade_histogram, numeric_hist

page_header("Dataset Explorer", "Browse the cleaned Mathematics and Portuguese datasets, check their quality and filter students.")

subject = st.radio("Dataset", SUBJECT_NAMES, horizontal=True, key="explorer_subject")
df = get_data(subject)

stat_cards([
    ("Students (rows)", f"{df.shape[0]:,}"),
    ("Columns", f"{df.shape[1]}"),
    ("Missing values", f"{int(df.isna().sum().sum())}"),
    ("Duplicate rows", f"{int(df.duplicated().sum())}"),
    ("Mean final grade", f"{df['G3'].mean():.2f}", f"range {df['G3'].min()} to {df['G3'].max()}"),
])

tab_prev, tab_cols, tab_quality, tab_stats, tab_dist = st.tabs(
    ["Preview and filters", "Column information", "Missing values and duplicates", "Descriptive statistics", "Distributions"])

with tab_prev:
    f1, f2, f3 = st.columns(3)
    with f1:
        sex = st.multiselect("Sex", list(FEATURES["sex"]["options"].keys()), default=list(FEATURES["sex"]["options"].keys()))
        school = st.multiselect("School", list(FEATURES["school"]["options"].keys()),
                                default=list(FEATURES["school"]["options"].keys()))
    with f2:
        study = st.multiselect("Study time category", [1, 2, 3, 4], default=[1, 2, 3, 4])
        g3 = st.slider("Final grade (G3)", 0, 20, (0, 20))
    with f3:
        a_max = int(df["absences"].max())
        absences = st.slider("Absences", 0, a_max, (0, a_max))
        age = st.slider("Age", int(df["age"].min()), int(df["age"].max()), (int(df["age"].min()), int(df["age"].max())))
    mask = (df["sex"].isin([FEATURES["sex"]["options"][s] for s in sex])
            & df["school"].isin([FEATURES["school"]["options"][s] for s in school])
            & df["studytime"].isin(study) & df["G3"].between(*g3)
            & df["absences"].between(*absences) & df["age"].between(*age))
    filtered = df[mask]
    st.caption(f"{len(filtered)} of {len(df)} students match the filters. Values are the numeric codes produced by the project's preprocessing.")
    show_df(filtered, hide_index=True, height=380)
    st.download_button("Download filtered rows (CSV)", filtered.to_csv(index=False).encode("utf-8"),
                       file_name=f"{subject.lower()}_filtered.csv", mime="text/csv")

with tab_cols:
    show_df(column_info(subject), hide_index=True, height=520)
    callout("<strong>How text columns were encoded in Part 1:</strong> school GP=0, MS=1; sex F=0, M=1; address R=0, U=1; "
            "famsize GT3=0, LE3=1; Pstatus A=0, T=1; yes/no columns no=0, yes=1; Mjob and Fjob at_home=0, health=1, other=2, "
            "services=3, teacher=4; reason course=0, home=1, other=2, reputation=3; guardian father=0, mother=1, other=2.", "steel")

with tab_quality:
    q1, q2 = st.columns(2)
    with q1:
        st.markdown("**Missing values per column**")
        miss = df.isna().sum().rename("Missing values").to_frame()
        show_df(miss, height=300)
        if int(miss["Missing values"].sum()) == 0:
            st.success("No missing values in any column.")
        else:
            st.warning(f"{int(miss['Missing values'].sum())} missing values found.")
    with q2:
        st.markdown("**Duplicate rows**")
        st.metric("Duplicated rows", int(df.duplicated().sum()))
        st.caption("The notebook checks duplicates in Part 1. The regression part also calls drop_duplicates(), "
                   f"which removes {len(df) - len(df.drop_duplicates())} rows here.")

with tab_stats:
    show_df(df.describe().T.round(2), height=520)

with tab_dist:
    show_chart(grade_histogram(df, subject, "G3"))
    col = st.selectbox("Choose a column", [c for c in df.columns if c != "G3"], index=list(df.columns).index("studytime"),
                       format_func=lambda c: f"{c} - {FEATURES[c]['meaning']}")
    if df[col].nunique() <= 25:
        show_chart(count_bars(df[col], f"{subject}: {col}", col))
    else:
        show_chart(numeric_hist(df[col], f"{subject}: {col}", col))
