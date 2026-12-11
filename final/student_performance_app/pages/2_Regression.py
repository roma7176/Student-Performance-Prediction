import streamlit as st

from utils.charts import actual_vs_predicted, importance_bar
from utils.config import RANDOM_STATE, REG_TEST_SIZE, SUBJECT_NAMES
from utils.features import pretty, student_form
from utils.loaders import get_data, get_models
from utils.ml_core import predict_grade
from utils.ui import finding, interpretation, page_header, show_chart, show_table, stat_cards

page_header("Regression", "Predict a student's final grade G3 (0 to 20).")

subject = st.radio("Dataset", SUBJECT_NAMES, horizontal=True)
reg = get_models()["regression"][subject]
df = get_data(subject)
best = reg["best_model"]                                  # the model our notebook selected (lowest CV RMSE)
best_row = reg["results"].set_index("Model").loc[best]

tab_pred, tab_perf, tab_feat = st.tabs(["Predict a grade", "How good is the model?", "Features and limits"])

# ---------------------------------------------------------------- predict
with tab_pred:
    interpretation("The model uses the earlier grades <strong>G1 and G2</strong> as inputs, exactly as in our notebook. "
                   "So the prediction mostly continues what the student already achieved. G3 is never an input.")
    st.caption(f"Model used: **{best}**, the model our notebook selected for {subject} (lowest cross-validation RMSE).")
    submitted, student = student_form(df, subject, "reg", include_grades=True, submit_label="Predict final grade")
    if submitted:
        grade, raw = predict_grade(reg, best, student)
        c1, c2 = st.columns([1, 1.3], gap="large")
        with c1:
            st.markdown(f'<div class="result-card"><div class="result-label">Predicted final grade (G3)</div>'
                        f'<div class="result-value">{grade:.1f}<span style="font-size:1.4rem"> / 20</span></div>'
                        f'<div class="result-sub">{best}, {subject}</div></div>', unsafe_allow_html=True)
            if abs(raw - grade) > 1e-9:
                st.caption(f"The raw model output ({raw:.2f}) was limited to the 0-20 grade scale.")
        with c2:
            st.markdown(f"- On students the model had never seen (test set), its predictions are off by about "
                        f"**{best_row['MAE']:.2f} grade points** on average (MAE).\n"
                        f"- You entered G2 = **{student['G2']}**, so the model expects a change of **{grade - student['G2']:+.1f}** points from G2 to G3.")
        st.caption("This is a new prediction, not an evaluation result. Evaluation results are in the next tab.")

# ---------------------------------------------------------------- performance
with tab_perf:
    st.markdown(f"We trained on {reg['n_train']} students and tested on {reg['n_test']} students the model never saw during training "
                f"(split {int((1 - REG_TEST_SIZE) * 100)}/{int(REG_TEST_SIZE * 100)}, random_state {RANDOM_STATE}).")
    stat_cards([("Selected model", best), ("MAE on test set", f"{best_row['MAE']:.2f}", "grade points"),
                ("RMSE on test set", f"{best_row['RMSE']:.2f}", "grade points"), ("R² on test set", f"{best_row['R2']:.2f}")])
    st.markdown("**All models we compared** (sorted by cross-validation RMSE, the selected model is first)")
    show_table(reg["results"][["Model", "CV RMSE", "MAE", "RMSE", "R2"]], digits=3)
    st.caption("The Baseline always predicts the average grade. A useful model must be clearly better than it.")
    show_chart(actual_vs_predicted(reg["y_test"], reg["predictions"][best], f"{subject}: actual vs predicted ({best})"))
    interpretation("Points close to the dashed line are accurate predictions.")
    with st.expander("What do these numbers mean?"):
        st.markdown(
            "- **MAE** (mean absolute error): the average gap between the predicted and the real grade, in grade points. Smaller is better.\n"
            "- **RMSE**: like MAE, but big mistakes count more. Smaller is better.\n"
            "- **R²**: how much of the difference between students' grades the model explains. 1 is perfect, 0 is no better than "
            "always predicting the average.\n"
            "- **CV RMSE**: RMSE averaged over 5 different splits of the training data. We use it to choose the model, so the test set stays untouched for the final check.")

# ---------------------------------------------------------------- features and limits
with tab_feat:
    show_chart(importance_bar(reg["importance"].rename(index=pretty), f"{subject}: Random Forest feature importance (top 10)", top=10))
    top = ", ".join(pretty(n) for n in reg["importance"].head(3).index)
    finding(f"The three features the Random Forest relies on most are: {top}.")
    interpretation("Importance only shows how this fitted model uses the features. It does not prove that a feature causes a higher grade. "
                   "As in our notebook (section 3.X), it is computed for the Random Forest even when another model was selected.")
    with st.expander("Limitations"):
        st.markdown(
            "- The results belong to these two datasets and to one train/test split.\n"
            "- G1 and G2 must be known at prediction time, so the model cannot predict at the start of the year.\n"
            "- Model settings are fixed and were not tuned extensively.\n"
            "- Some students appear in both subjects, so the datasets are modelled separately.\n"
            "- Predictions describe patterns in the data and are not causes.")
    with st.expander("How the models were built"):
        st.markdown(
            "Duplicate rows removed, then one-hot encoding for Mjob, Fjob, reason and guardian. Models: Baseline (average), "
            "Linear Regression, Decision Tree (max depth 5) and Random Forest (100 trees). The selected model has the lowest "
            "5-fold cross-validation RMSE on the training set.")
