"""
Machine-learning core of the app. It contains no Streamlit code.

Everything here repeats the methodology of the final notebook
(Student_Performance_Prediction_Final.ipynb): same cleaned CSV files, same
preprocessing, same splits, same models and parameters, same random seeds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (ExtraTreesClassifier, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score,
                             classification_report, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score,
                             silhouette_score)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .config import (CLASS_NAMES, CLS_TEST_SIZE, CLUSTER_FEATURES, DATA_DIR,
                     GRADE_BINS, NOMINAL_CATEGORIES, NOMINAL_COLUMNS,
                     PROFILE_FEATURES, RANDOM_STATE, REG_TEST_SIZE, SUBJECTS,
                     TARGET)


# --------------------------------------------------------------------------
# Data and shared preprocessing
# --------------------------------------------------------------------------
def load_raw(subject: str) -> pd.DataFrame:
    """The cleaned CSV produced by Part 1 of the notebook (text columns already mapped to numbers)."""
    return pd.read_csv(DATA_DIR / SUBJECTS[subject]["file"])


def encode_features(X: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """
    One-hot encode Mjob, Fjob, reason and guardian with the category lists that are
    fixed in the notebook. When `columns` is given (inference), the result is aligned to
    exactly the training columns, so a single student row is encoded like the training data.
    """
    X = X.copy()
    for col in NOMINAL_COLUMNS:
        X[col] = pd.Categorical(X[col], categories=NOMINAL_CATEGORIES[col])
    X = pd.get_dummies(X, columns=NOMINAL_COLUMNS, dtype=int)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0)
    return X


def add_performance_level(df: pd.DataFrame) -> pd.DataFrame:
    """Part 4 target: Low 0-9, Medium 10-14, High 15-20."""
    out = df.copy()
    out["Performance"] = pd.cut(out[TARGET], bins=GRADE_BINS, labels=CLASS_NAMES, include_lowest=True)
    return out


# --------------------------------------------------------------------------
# Part 3 - Regression
# --------------------------------------------------------------------------
def _regression_models() -> dict:
    return {
        "Baseline": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE),
    }


def train_regression(subject: str) -> dict:
    df = load_raw(subject)
    data = df.drop_duplicates().copy()
    X = encode_features(data.drop(columns=[TARGET]))
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=REG_TEST_SIZE, random_state=RANDOM_STATE)
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    models, rows, preds = {}, [], {}
    for name, model in _regression_models().items():
        cv_rmse = -cross_val_score(model, X_train, y_train, cv=cv,
                                   scoring="neg_root_mean_squared_error").mean()
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        mse = mean_squared_error(y_test, pred)
        rows.append({"Model": name, "CV RMSE": cv_rmse,
                     "MAE": mean_absolute_error(y_test, pred), "MSE": mse,
                     "RMSE": float(np.sqrt(mse)), "R2": r2_score(y_test, pred)})
        models[name] = model
        preds[name] = pred
    results = pd.DataFrame(rows).sort_values("CV RMSE").reset_index(drop=True)
    importance = pd.Series(models["Random Forest"].feature_importances_, index=X.columns,
                           name="Importance").sort_values(ascending=False)
    return {
        "models": models, "results": results, "columns": list(X.columns),
        "y_test": y_test.to_numpy(), "X_test": X_test, "predictions": preds,
        "importance": importance, "best_model": results.iloc[0]["Model"],
        "n_train": len(X_train), "n_test": len(X_test),
        "train_mean": float(y_train.mean()),
    }


# --------------------------------------------------------------------------
# Part 4 - Classification
# --------------------------------------------------------------------------
def _classification_models() -> dict:
    def pipe(model):
        return Pipeline([("scaler", StandardScaler()), ("model", model)])
    return {
        "Dummy (majority baseline)": pipe(DummyClassifier(strategy="most_frequent")),
        "Logistic Regression": pipe(LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
        "Decision Tree": pipe(DecisionTreeClassifier(
            class_weight="balanced", random_state=RANDOM_STATE)),
        "Random Forest": pipe(RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE)),
        "Extra Trees": pipe(ExtraTreesClassifier(
            n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE)),
        "Support Vector Machine (RBF)": pipe(SVC(
            class_weight="balanced", random_state=RANDOM_STATE)),
    }


def train_classification(subject: str, with_grades: bool = True) -> dict:
    df = add_performance_level(load_raw(subject))
    y = df["Performance"].astype(str)
    X = df.drop(columns=[TARGET, "Performance"]).copy()
    if not with_grades:
        X = X.drop(columns=["G1", "G2"])
    X = encode_features(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=CLS_TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

    models, rows, reports, matrices = {}, [], {}, {}
    for name, model in _classification_models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        models[name] = model
        rows.append({
            "Dataset": SUBJECTS[subject]["short"],
            "Features": "With G1/G2" if with_grades else "Without G1/G2",
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Macro Precision": precision_score(y_test, pred, average="macro", zero_division=0),
            "Macro Recall": recall_score(y_test, pred, average="macro", zero_division=0),
            "Macro F1": f1_score(y_test, pred, average="macro", zero_division=0),
            "Weighted F1": f1_score(y_test, pred, average="weighted", zero_division=0),
        })
        reports[name] = classification_report(
            y_test, pred, labels=CLASS_NAMES, target_names=CLASS_NAMES,
            zero_division=0, output_dict=True)
        matrices[name] = confusion_matrix(y_test, pred, labels=CLASS_NAMES)
    results = pd.DataFrame(rows)
    best = results.sort_values("Macro F1", ascending=False).iloc[0]["Model"]
    rf = models["Random Forest"].named_steps["model"]
    importance = pd.Series(rf.feature_importances_, index=X.columns,
                           name="Importance").sort_values(ascending=False)
    return {
        "models": models, "results": results, "columns": list(X.columns),
        "reports": reports, "matrices": matrices, "best_model": best,
        "importance": importance, "n_train": len(X_train), "n_test": len(X_test),
        "class_counts": df["Performance"].astype(str).value_counts().reindex(CLASS_NAMES),
        "with_grades": with_grades,
    }


# --------------------------------------------------------------------------
# Part 5 - Clustering
# --------------------------------------------------------------------------
def _dbscan_parameter_search(X, min_samples_values=(5, 10, 15), percentiles=(60, 70, 80, 90, 95)):
    """Same search and selection rule as the notebook."""
    records, candidates = [], {}
    for min_samples in min_samples_values:
        neighbors = NearestNeighbors(n_neighbors=min_samples).fit(X)
        distances, _ = neighbors.kneighbors(X)
        kth = np.sort(distances[:, -1])
        for eps in np.unique(np.round(np.percentile(kth, percentiles), 3)):
            labels = DBSCAN(eps=float(eps), min_samples=min_samples).fit_predict(X)
            n_clusters = len(set(labels) - {-1})
            noise = int((labels == -1).sum())
            mask = labels != -1
            n_non_noise = int(mask.sum())
            score, note = np.nan, "Not calculated: fewer than 2 non-noise clusters"
            if n_clusters >= 2 and n_non_noise > n_clusters:
                score = silhouette_score(X[mask], labels[mask])
                note = "Calculated on non-noise observations only"
            candidates[(float(eps), int(min_samples))] = labels
            records.append({"eps": float(eps), "min_samples": int(min_samples),
                            "Clusters (excluding noise)": n_clusters, "Noise points": noise,
                            "Noise %": noise / len(labels) * 100,
                            "Non-noise points": n_non_noise,
                            "Silhouette (non-noise only)": score, "Score note": note})
    results = pd.DataFrame(records)
    valid = results[results["Silhouette (non-noise only)"].notna() & (results["Noise %"] <= 50)]
    if not valid.empty:
        row = valid.sort_values(["Silhouette (non-noise only)", "Noise %"],
                                ascending=[False, True]).iloc[0]
        reason = ("Highest valid non-noise Silhouette Score among configurations "
                  "with no more than 50% noise.")
    else:
        row = results.sort_values(["Non-noise points", "Clusters (excluding noise)", "Noise %"],
                                  ascending=[False, False, True]).iloc[0]
        reason = ("No configuration met the valid-score / 50%-noise rule. Selected the "
                  "configuration with the greatest non-noise coverage; interpret with caution.")
    key = (float(row["eps"]), int(row["min_samples"]))
    return results, key, candidates[key], reason


def _safe_silhouette(X, labels, exclude_noise=False):
    labels = np.asarray(labels)
    mask = labels != -1 if exclude_noise else np.ones(len(labels), dtype=bool)
    sel = labels[mask]
    if len(set(sel)) < 2 or len(sel) <= len(set(sel)):
        return np.nan
    return silhouette_score(X[mask], sel)


def run_clustering(subject: str) -> dict:
    df = load_raw(subject)
    X = df[CLUSTER_FEATURES].copy()
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    km_rows, ag_rows = [], []
    for k in range(2, 8):
        km_rows.append({"K": k, "Silhouette": silhouette_score(
            Xs, KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit_predict(Xs))})
        ag_rows.append({"K": k, "Silhouette": silhouette_score(
            Xs, AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xs))})

    km_labels = KMeans(n_clusters=2, random_state=RANDOM_STATE, n_init=10).fit_predict(Xs)
    ag_labels = AgglomerativeClustering(n_clusters=2, linkage="ward").fit_predict(Xs)
    search, params, db_labels, reason = _dbscan_parameter_search(Xs)
    pca = PCA(n_components=2)
    coords = pca.fit_transform(Xs)
    db_clusters = len(set(db_labels) - {-1})
    noise = int((db_labels == -1).sum())

    return {
        "data": df, "coords": coords, "pca_variance": float(pca.explained_variance_ratio_.sum()),
        "kmeans_sweep": pd.DataFrame(km_rows), "agglo_sweep": pd.DataFrame(ag_rows),
        "labels": {"K-Means": km_labels, "Agglomerative": ag_labels, "DBSCAN": db_labels},
        "scores": {"K-Means": silhouette_score(Xs, km_labels),
                   "Agglomerative": silhouette_score(Xs, ag_labels),
                   "DBSCAN": _safe_silhouette(Xs, db_labels, exclude_noise=True)},
        "ari": adjusted_rand_score(km_labels, ag_labels),
        "dbscan": {"search": search, "eps": params[0], "min_samples": params[1], "reason": reason,
                   "n_clusters": db_clusters, "noise": noise,
                   "noise_pct": round(noise / len(db_labels) * 100, 2)},
    }


def cluster_profile(df: pd.DataFrame, labels, include_noise: bool = False) -> pd.DataFrame:
    """Mean of the interpretation columns per cluster (G3 is used only here, never to form clusters)."""
    temp = df.copy()
    temp["Cluster"] = np.asarray(labels)
    if not include_noise:
        temp = temp[temp["Cluster"] != -1]
    counts = temp["Cluster"].value_counts().sort_index().rename("Students")
    means = temp.groupby("Cluster")[PROFILE_FEATURES].mean().round(2)
    return counts.to_frame().join(means)


# --------------------------------------------------------------------------
# Predicting one new student
# --------------------------------------------------------------------------
# A new student is encoded with the SAME function used for training (encode_features),
# then aligned to the exact training columns, so the model sees the same layout as in training.
def predict_grade(reg: dict, model_name: str, student: dict) -> tuple[float, float]:
    """Returns (grade shown on the 0-20 scale, raw model output)."""
    X = encode_features(pd.DataFrame([student]), reg["columns"])
    raw = float(reg["models"][model_name].predict(X)[0])
    return float(np.clip(raw, 0, 20)), raw


def predict_class(cls: dict, model_name: str, student: dict) -> str:
    X = encode_features(pd.DataFrame([student]), cls["columns"])
    return str(cls["models"][model_name].predict(X)[0])


# --------------------------------------------------------------------------
# Training everything once (the app caches this)
# --------------------------------------------------------------------------
def build_artifacts() -> dict:
    art = {"sklearn_version": sklearn.__version__, "regression": {}, "classification": {},
           "clustering": {}}
    for subject in SUBJECTS:
        art["regression"][subject] = train_regression(subject)
        art["classification"][subject] = {
            "with": train_classification(subject, True),
            "without": train_classification(subject, False)}
        art["clustering"][subject] = run_clustering(subject)
    return art
