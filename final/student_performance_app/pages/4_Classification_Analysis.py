import pandas as pd
import streamlit as st

from utils.config import CLASS_NAMES, CLASS_RANGES, SUBJECT_NAMES
from utils.data_loader import get_data
from utils.features import pretty
from utils.forms import student_form
from utils.model_loader import get_artifacts
from utils.predictions import build_input_row, predict_classification
from utils.ui import callout, page_header, show_chart, show_df, show_table, stat_cards
from utils.visualizations import class_distribution, confusion_fig, grouped_bars, importance_bar, probability_bar

page_header("Classification", "Predict whether a student's final performance is Low, Medium or High (models from Part 4 of the notebook).")

art = get_artifacts()
c_a, c_b = st.columns(2)
with c_a:
    subject = st.radio("Dataset", SUBJECT_NAMES, horizontal=True, key="cls_subject")
with c_b:
    feature_set = st.radio("Inputs", ["With G1 and G2", "Without G1 and G2"], horizontal=True, key="cls_features",
                           help="With G1 and G2 is the main experiment. Without them is the additional experiment in the notebook (section 4.5).")
with_grades = feature_set == "With G1 and G2"
cls = art["classification"][subject]["with" if with_grades else "without"]
df = get_data(subject)

st.markdown(" ".join(f"**{c}**: {r}." for c, r in CLASS_RANGES.items()))
if with_grades:
    callout("<strong>This prediction relies on previous grades.</strong> G1 and G2 are inputs in the main experiment, "
            "so the model mostly recognises students whose earlier grades already point to a level. G3 is never an input.", "steel")
else:
    callout("<strong>Without G1 and G2</strong> the model only sees student background and habits. The notebook shows this is a "
            "harder task, so expect lower accuracy (see the Model performance tab).", "steel")

models = list(cls["models"].keys())
tab_pred, tab_perf, tab_cm, tab_imp = st.tabs(["Predict a class", "Model performance", "Confusion matrix and report", "Feature importance"])

with tab_pred:
    model_name = st.selectbox("Model", models, index=models.index(cls["best_model"]), key=f"cls_model_{subject}_{with_grades}",
                              help="The default is the model with the best macro F1 in the notebook.")
    if model_name == cls["best_model"]:
        st.caption("This is the notebook's best model for this subject and input set (highest macro F1).")
    if model_name.startswith("Dummy"):
        st.caption("The dummy model always predicts the most common class. It is a baseline for comparison.")
    submitted, values = student_form(df, subject, f"cls{int(with_grades)}", include_grades=with_grades,
                                     submit_label="Predict performance class")
    state_key = f"cls_last_inputs_{subject}_{int(with_grades)}"
    if submitted:
        st.session_state[state_key] = values
    saved = st.session_state.get(state_key)
    if saved is not None:
        values = saved
        st.caption("Showing the prediction for the last submitted inputs. Change the model above or submit new inputs to update it.")
        try:
            res = predict_classification(cls, model_name, build_input_row(values))
        except Exception as exc:
            st.error(f"The prediction could not be computed: {exc}")
        else:
            r1, r2 = st.columns([1, 1.25], gap="large")
            with r1:
                st.markdown(
                    f'<div class="result-card"><div class="result-label">Predicted performance class</div>'
                    f'<div class="result-value">{res["label"]}</div>'
                    f'<div class="result-sub">{res["range"]} on the final grade</div>'
                    f'<span class="pill">{model_name}</span></div>', unsafe_allow_html=True)
            with r2:
                m = res["metrics"]
                st.markdown("**How reliable is this model?**")
                st.markdown(f"- Accuracy on held-out test students: **{m['Accuracy']:.1%}**\n"
                            f"- Macro F1 (treats the three classes equally): **{m['Macro F1']:.3f}**\n"
                            f"- Macro precision **{m['Macro Precision']:.3f}**, macro recall **{m['Macro Recall']:.3f}**")
                if res["proba"] is not None:
                    show_chart(probability_bar(res["proba"]))
                else:
                    st.caption("This model type does not provide class probabilities in the notebook configuration.")
            st.caption("This is a new prediction, not an evaluation result. The Low, Medium and High cutoffs are a project decision, not an official grading scheme.")

with tab_perf:
    st.markdown(f"Stratified split: **{cls['n_train']}** training and **{cls['n_test']}** test students (25%), random_state 42. "
                "The best model is chosen by macro F1.")
    res_df = cls["results"].sort_values("Macro F1", ascending=False).drop(columns=["Dataset", "Features"]).reset_index(drop=True)
    best = res_df.iloc[0]
    stat_cards([("Best model", best["Model"]), ("Accuracy", f"{best['Accuracy']:.3f}"), ("Macro F1", f"{best['Macro F1']:.3f}"),
                ("Weighted F1", f"{best['Weighted F1']:.3f}")])
    show_table(res_df, digits=3, best_max=["Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Weighted F1"])
    show_chart(grouped_bars(res_df["Model"].tolist(), {"Accuracy": res_df["Accuracy"].tolist(), "Macro F1": res_df["Macro F1"].tolist()},
                            f"{subject}: accuracy and macro F1 ({feature_set.lower()})", "Score", yrange=[0, 1.1]))
    st.markdown("**Effect of removing G1 and G2 (best macro F1 per subject)**")
    rows = []
    for s in SUBJECT_NAMES:
        for key, label in [("with", "With G1/G2"), ("without", "Without G1/G2")]:
            r = art["classification"][s][key]["results"].sort_values("Macro F1", ascending=False).iloc[0]
            rows.append({"Subject": s, "Inputs": label, "Best model": r["Model"], "Accuracy": r["Accuracy"], "Macro F1": r["Macro F1"]})
    show_table(pd.DataFrame(rows), digits=3)
    show_chart(class_distribution(cls["class_counts"], f"{subject}: class distribution (all students)"))

with tab_cm:
    pick = st.selectbox("Model", models, index=models.index(cls["best_model"]), key=f"cls_cm_model_{subject}_{with_grades}")
    left, right = st.columns([1, 1], gap="medium")
    with left:
        show_chart(confusion_fig(cls["matrices"][pick], CLASS_NAMES, f"{subject}: {pick}"))
    with right:
        rep = pd.DataFrame(cls["reports"][pick]).T
        rep = rep.rename(columns={"precision": "Precision", "recall": "Recall", "f1-score": "F1", "support": "Students"})
        rep.loc["accuracy", "Students"] = rep.loc["macro avg", "Students"]  # sklearn stores the accuracy there
        rep["Students"] = rep["Students"].round().astype(int)
        rep.index.name = "Class"
        st.markdown("**Classification report (test set)**")
        show_table(rep.reset_index(), digits=3, hide_index=True)
        st.caption("Rows show the actual class, columns the predicted class. The diagonal holds the correct predictions.")

with tab_imp:
    show_chart(importance_bar(cls["importance"].rename(index=pretty), f"{subject}: Random Forest feature importance ({feature_set.lower()})", top=15))
    st.caption("Importance comes from the Random Forest classifier and describes the fitted model. It does not establish cause and effect.")
