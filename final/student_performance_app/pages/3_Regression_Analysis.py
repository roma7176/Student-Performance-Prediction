import pandas as pd
import streamlit as st

from utils.config import CLASS_NAMES, GRADE_BINS, SUBJECT_NAMES
from utils.data_loader import get_data
from utils.forms import student_form
from utils.model_loader import get_artifacts
from utils.predictions import build_input_row, predict_regression
from utils.ui import callout, page_header, show_chart, show_table, stat_cards
from utils.visualizations import actual_vs_predicted, contribution_bar, importance_bar

page_header("Regression", "Predict a student's final grade (G3, 0 to 20) with the models trained in Part 3 of the notebook.")

art = get_artifacts()
subject = st.radio("Dataset", SUBJECT_NAMES, horizontal=True, key="reg_subject")
reg = art["regression"][subject]
df = get_data(subject)
predictors = ["Linear Regression", "Decision Tree", "Random Forest"]

callout("<strong>Late-year prediction.</strong> These models use the earlier grades <strong>G1 and G2</strong> together with the "
        "other student information, exactly as in the notebook. A prediction therefore relies heavily on how the student "
        "already performed. G3 is never an input.", "steel")

tab_pred, tab_perf, tab_imp = st.tabs(["Predict a grade", "Model performance", "Feature importance"])

# ---------------------------------------------------------------- predict
with tab_pred:
    model_name = st.selectbox("Model", predictors, index=predictors.index(reg["best_model"]) if reg["best_model"] in predictors else 0,
                              key=f"reg_model_{subject}",
                              help="The default is the model with the lowest cross-validation RMSE in the notebook.")
    if model_name == reg["best_model"]:
        st.caption("This is the notebook's selected model for this subject (lowest cross-validation RMSE).")
    submitted, values = student_form(df, subject, "reg", include_grades=True, submit_label="Predict final grade")

    state_key = f"reg_last_inputs_{subject}"
    if submitted:
        st.session_state[state_key] = values
    saved = st.session_state.get(state_key)
    if saved is not None:
        values = saved
        st.caption("Showing the prediction for the last submitted inputs. Change the model above or submit new inputs to update it.")
        try:
            res = predict_regression(reg, model_name, build_input_row(values))
        except Exception as exc:  # keep the page usable if something unexpected happens
            st.error(f"The prediction could not be computed: {exc}")
        else:
            grade = res["grade"]
            level = pd.cut([round(grade)], bins=GRADE_BINS, labels=CLASS_NAMES, include_lowest=True)[0]
            r1, r2 = st.columns([1, 1.25], gap="large")
            with r1:
                st.markdown(
                    f'<div class="result-card"><div class="result-label">Predicted final grade (G3)</div>'
                    f'<div class="result-value">{grade:.1f}<span style="font-size:1.4rem"> / 20</span></div>'
                    f'<div class="result-sub">{model_name}, {subject}</div>'
                    f'<span class="pill">{level} range on the Part 4 scale</span></div>', unsafe_allow_html=True)
                if res["clipped"]:
                    st.caption(f"The linear model's raw output ({res['raw']:.2f}) was limited to the 0-20 grade scale for display.")
            with r2:
                m = res["metrics"]
                diff_mean = grade - reg["train_mean"]
                st.markdown("**How to read this prediction**")
                st.markdown(
                    f"- The average final grade in the training data is **{reg['train_mean']:.1f}**; this prediction is **{diff_mean:+.1f}** points from it.\n"
                    f"- The student's G2 is **{values['G2']}**, so the model expects a change of **{grade - values['G2']:+.1f}** points from G2 to G3.\n"
                    f"- On held-out test students this model is off by about **{m['MAE']:.2f}** grade points on average (MAE) "
                    f"and **{m['RMSE']:.2f}** by RMSE, with R² of **{m['R2']:.2f}**.\n"
                    f"- The grade {'is' if grade >= 10 else 'is not'} at or above 10, the cutoff used in the notebook's grade analysis.")
            if res["drivers"] is not None:
                d = res["drivers"]
                title = ("What moves this prediction (this student, grade points)" if d["kind"] == "contribution"
                         else "Features this model relies on most")
                chart = (contribution_bar(d["series"], title) if d["kind"] == "contribution"
                         else importance_bar(d["series"], title, top=8))
                show_chart(chart)
                st.caption(d["intercept_note"])
            st.caption("This is a new prediction from the trained model, not an evaluation result. "
                       "Evaluation metrics are on the Model performance tab.")

# ---------------------------------------------------------------- performance
with tab_perf:
    st.markdown(f"Test set: **{reg['n_test']}** students (20%), training set: **{reg['n_train']}** students, random_state 42. "
                "The best model is the one with the lowest 5-fold cross-validation RMSE on the training data.")
    best = reg["results"].iloc[0]
    stat_cards([("Selected model", best["Model"]), ("Test RMSE", f"{best['RMSE']:.3f}", "grade points"),
                ("Test MAE", f"{best['MAE']:.3f}", "grade points"), ("Test R²", f"{best['R2']:.3f}")])
    show_table(reg["results"], digits=3, best_min=["CV RMSE", "MAE", "MSE", "RMSE"], best_max=["R2"])
    compare = st.selectbox("Actual vs predicted for", list(reg["models"].keys()),
                           index=list(reg["models"].keys()).index(reg["best_model"]), key=f"reg_avp_{subject}")
    show_chart(actual_vs_predicted(reg["y_test"], reg["predictions"][compare], f"{subject}: actual vs predicted ({compare})"))
    callout("Points close to the dashed line are accurate predictions. The baseline simply predicts the average training grade, "
            "so it shows how much the real models improve on a constant guess.")

# ---------------------------------------------------------------- importance
with tab_imp:
    show_chart(importance_bar(reg["importance"], f"{subject}: Random Forest feature importance (top 15)", top=15))
    st.caption("Model-based importance describes how this fitted Random Forest uses each feature. It does not prove cause and effect.")
