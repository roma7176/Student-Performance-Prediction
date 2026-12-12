import streamlit as st

from utils.charts import hero_distribution
from utils.loaders import get_all, get_models
from utils.ui import show_chart, stat_cards, task_card

data = get_all()
mat, por = data["Mathematics"], data["Portuguese"]
models = get_models()

# ---------------------------------------------------------------- hero
with st.container(key="hero"):
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.markdown(
            '<h1>Student Performance Prediction</h1>'
            '<p class="hero-sub">Machine Learning-Based Academic Performance Analysis</p>'
            '<p class="hero-text">Our course project on the UCI Student Performance data. We explore the data, '
            'predict final grades, classify students as Low, Medium or High, and group similar students.</p>',
            unsafe_allow_html=True)
    with right:
        show_chart(hero_distribution(mat, por))

# ---------------------------------------------------------------- numbers calculated from the CSV files
st.markdown("## The data")
stat_cards([
    ("Mathematics students", f"{len(mat)}", f"mean final grade {mat['G3'].mean():.2f}"),
    ("Portuguese students", f"{len(por)}", f"mean final grade {por['G3'].mean():.2f}"),
    ("Columns per dataset", f"{mat.shape[1]}", "30 student attributes + G1, G2, G3"),
    ("Missing values / duplicate rows", f"{int(mat.isna().sum().sum() + por.isna().sum().sum())} / "
                                        f"{int(mat.duplicated().sum() + por.duplicated().sum())}", "in the cleaned files"),
])

# ---------------------------------------------------------------- the four tasks, each with one real result
st.markdown("## What this app shows")
reg_m, reg_p = models["regression"]["Mathematics"], models["regression"]["Portuguese"]
rm, rp = reg_m["results"].iloc[0], reg_p["results"].iloc[0]
cls_m = models["classification"]["Mathematics"]["with"]["results"].sort_values("Macro F1", ascending=False).iloc[0]
cls_p = models["classification"]["Portuguese"]["with"]["results"].sort_values("Macro F1", ascending=False).iloc[0]
clu_m, clu_p = models["clustering"]["Mathematics"], models["clustering"]["Portuguese"]

a, b = st.columns(2, gap="medium")
with a:
    task_card("eda", "Dataset & EDA", "Check the data, then see how grades relate to study time, absences and earlier grades.",
              "pages/1_Dataset_and_EDA.py", ":material/monitoring:")
with b:
    task_card("regression", "Regression", "Predict the final grade G3 (0 to 20).", "pages/2_Regression.py",
              ":material/trending_up:", [f"Math: {rm['Model']}, R² {rm['R2']:.2f}", f"Portuguese: {rp['Model']}, R² {rp['R2']:.2f}"])
c, d = st.columns(2, gap="medium")
with c:
    task_card("classification", "Classification", "Predict the performance class: Low (0-9), Medium (10-14) or High (15-20).",
              "pages/3_Classification.py", ":material/category:",
              [f"Math: {cls_m['Model']}, accuracy {cls_m['Accuracy']:.2f}", f"Portuguese: {cls_p['Model']}, accuracy {cls_p['Accuracy']:.2f}"])
with d:
    task_card("clustering", "Clustering", "Group similar students without using the final grade.", "pages/4_Clustering.py",
              ":material/bubble_chart:",
              [f"K-Means silhouette: {clu_m['scores']['K-Means']:.2f} (Math), {clu_p['scores']['K-Means']:.2f} (Portuguese)"])

st.caption("Regression and classification use the earlier grades G1 and G2 as inputs, as in our notebook. "
           "Source: Cortez & Silva (2008), UCI Machine Learning Repository.")
