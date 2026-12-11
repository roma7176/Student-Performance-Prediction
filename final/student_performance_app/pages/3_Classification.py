import pandas as pd
import streamlit as st

from utils.charts import class_distribution, confusion_fig, importance_bar
from utils.config import CLASS_NAMES, CLASS_RANGES, CLS_TEST_SIZE, RANDOM_STATE, SUBJECT_NAMES
from utils.features import pretty, student_form
from utils.loaders import get_data, get_models
from utils.ml_core import predict_class
from utils.ui import finding, interpretation, page_header, show_chart, show_table, stat_cards

page_header("Classification", "Predict whether a student's final performance is Low, Medium or High.")

models = get_models()["classification"]
col_a, col_b = st.columns(2)
with col_a:
    subject = st.radio("Dataset", SUBJECT_NAMES, horizontal=True)
with col_b:
    inputs = st.radio("Inputs", ["With G1 and G2", "Without G1 and G2"], horizontal=True,
                      help="With G1 and G2 is the main experiment. Without them is the additional experiment 4.5 in our notebook.")
with_grades = inputs == "With G1 and G2"
cls = models[subject]["with" if with_grades else "without"]
df = get_data(subject)
best = cls["best_model"]                                  # best macro F1 in our notebook
best_row = cls["results"].set_index("Model").loc[best]

st.markdown(" ".join(f"**{name}**: {rng}." for name, rng in CLASS_RANGES.items()))
tab_pred, tab_perf, tab_feat = st.tabs(["Predict a class", "How good is the model?", "Features and limits"])

# ---------------------------------------------------------------- predict
with tab_pred:
    if with_grades:
        interpretation("The model uses <strong>G1 and G2</strong> as inputs, so it mostly recognises students whose earlier grades "
                       "already point to a level. G3 is never an input.")
    else:
        interpretation("Without G1 and G2 the model only sees background and habits. The next tab shows that this is harder.")
    st.caption(f"Model used: **{best}**, the best model for {subject} in our notebook (highest macro F1).")
    submitted, student = student_form(df, subject, f"cls{int(with_grades)}", include_grades=with_grades,
                                      submit_label="Predict performance class")
    if submitted:
        label = predict_class(cls, best, student)
        c1, c2 = st.columns([1, 1.3], gap="large")
        with c1:
            st.markdown(f'<div class="result-card"><div class="result-label">Predicted performance class</div>'
                        f'<div class="result-value">{label}</div><div class="result-sub">{CLASS_RANGES[label]} on the final grade</div></div>',
                        unsafe_allow_html=True)
        with c2:
            st.markdown(f"- On students the model had never seen (test set) it was correct **{best_row['Accuracy']:.0%}** of the time (accuracy).\n"
                        f"- Macro F1, which treats Low, Medium and High equally, is **{best_row['Macro F1']:.2f}**.")
        st.caption("This is a new prediction, not an evaluation result. The Low / Medium / High cutoffs are our own project choice.")

# ---------------------------------------------------------------- performance
with tab_perf:
    st.markdown(f"We trained on {cls['n_train']} students and tested on {cls['n_test']} students the model never saw "
                f"(split {int((1 - CLS_TEST_SIZE) * 100)}/{int(CLS_TEST_SIZE * 100)}, stratified so every class appears in both parts, random_state {RANDOM_STATE}).")
    stat_cards([("Best model", best), ("Accuracy", f"{best_row['Accuracy']:.3f}"), ("Macro F1", f"{best_row['Macro F1']:.3f}")])
    st.markdown("**All models we compared** (sorted by macro F1)")
    table = cls["results"].sort_values("Macro F1", ascending=False)
    show_table(table[["Model", "Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]], digits=3)
    st.caption("The Dummy model always predicts the most common class. A useful model must be clearly better than it.")

    left, right = st.columns(2, gap="medium")
    with left:
        show_chart(confusion_fig(cls["matrices"][best], CLASS_NAMES, f"{best}"))
    with right:
        rep = pd.DataFrame(cls["reports"][best]).T.loc[CLASS_NAMES + ["macro avg"]]
        rep = rep.rename(columns={"precision": "Precision", "recall": "Recall", "f1-score": "F1", "support": "Students"})
        rep["Students"] = rep["Students"].round().astype(int)
        st.markdown("**Classification report (test set)**")
        show_table(rep.rename_axis("Class").reset_index(), digits=2)
    interpretation("In the confusion matrix, rows are the real classes and columns the predicted ones. Numbers on the diagonal are correct predictions.")

    st.markdown("**Effect of removing G1 and G2** (best model of each case)")
    rows = []
    for s in SUBJECT_NAMES:
        for key, name in [("with", "With G1 and G2"), ("without", "Without G1 and G2")]:
            r = models[s][key]["results"].sort_values("Macro F1", ascending=False).iloc[0]
            rows.append({"Dataset": s, "Inputs": name, "Best model": r["Model"], "Accuracy": r["Accuracy"], "Macro F1": r["Macro F1"]})
    show_table(pd.DataFrame(rows), digits=3)

    with st.expander("What do these numbers mean?"):
        st.markdown(
            "- **Accuracy**: the share of students whose class was predicted correctly.\n"
            "- **Precision** (for one class): of the students predicted as that class, how many really are.\n"
            "- **Recall** (for one class): of the students who really are that class, how many the model found.\n"
            "- **F1**: one number that combines precision and recall. **Macro** means we average the three classes equally, "
            "so a small class like High counts as much as a big one.\n"
            "- **Confusion matrix**: a table of real class against predicted class.")

# ---------------------------------------------------------------- features and limits
with tab_feat:
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        show_chart(class_distribution(cls["class_counts"], f"{subject}: students per class"))
    with c2:
        show_chart(importance_bar(cls["importance"].rename(index=pretty), "Random Forest feature importance (top 10)", top=10, height=320))
    top = ", ".join(pretty(n) for n in cls["importance"].head(3).index)
    finding(f"The three features the Random Forest classifier relies on most are: {top}.")
    interpretation("Importance only shows how this fitted model uses the features. It does not prove that a feature causes a performance level.")
    with st.expander("Limitations"):
        st.markdown(
            "- The classes are not equal in size, which is why we use macro F1 and balanced class weights.\n"
            "- We compared the models on the test set and picked the best one from those results, so its score can be slightly optimistic.\n"
            "- With G1 and G2 the task is much easier, but they must be known at prediction time.\n"
            "- The results belong to these two datasets and to one split. Some students appear in both subjects.\n"
            "- The Low / Medium / High cutoffs are our own choice, not an official grading scheme.")
    with st.expander("How the models were built"):
        st.markdown(
            "G3 is turned into Low / Medium / High and then removed from the inputs. Nominal columns (Mjob, Fjob, reason, guardian) are one-hot "
            "encoded. Every model is a pipeline with a standard scaler fitted on the training data only. Models: Dummy, Logistic Regression, "
            "Decision Tree, Random Forest (300 trees), Extra Trees (300 trees) and SVM (RBF), with balanced class weights.")
