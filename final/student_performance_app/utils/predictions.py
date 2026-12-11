"""Inference helpers. They reuse the training-time encoding from ml_core, so inputs are transformed exactly like the training data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CLASS_NAMES, CLASS_RANGES
from .features import RAW_FEATURES, pretty
from .ml_core import encode_features


def build_input_row(values: dict) -> pd.DataFrame:
    """One student as a raw row in the same column layout as the cleaned CSV (without G3)."""
    return pd.DataFrame([{c: values[c] for c in RAW_FEATURES}])


def predict_regression(reg: dict, model_name: str, row: pd.DataFrame) -> dict:
    X = encode_features(row, reg["columns"])
    raw = float(reg["models"][model_name].predict(X)[0])
    shown = float(np.clip(raw, 0, 20))
    out = {"raw": raw, "grade": shown, "clipped": abs(raw - shown) > 1e-9}
    out["metrics"] = reg["results"].set_index("Model").loc[model_name].to_dict()

    model = reg["models"][model_name]
    if model_name == "Linear Regression":
        # Exact decomposition of the linear model: coefficient x (value - training mean)
        contrib = pd.Series(model.coef_ * (X.iloc[0] - reg["train_feature_means"]).to_numpy(), index=X.columns)
        contrib = contrib[contrib.abs().sort_values(ascending=False).index].head(8)
        out["drivers"] = {"kind": "contribution", "series": contrib.rename(index=pretty),
                          "intercept_note": "Each bar shows how far this feature moves the prediction away from the "
                                            "average training student (grade points)."}
    elif model_name in ("Decision Tree", "Random Forest"):
        imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False).head(8)
        out["drivers"] = {"kind": "importance", "series": imp.rename(index=pretty),
                          "intercept_note": "These are the features this fitted model relies on most overall. "
                                            "They describe the model, not a cause-and-effect for this student."}
    else:
        out["drivers"] = None
    return out


def predict_classification(cls: dict, model_name: str, row: pd.DataFrame) -> dict:
    X = encode_features(row, cls["columns"])
    model = cls["models"][model_name]
    label = str(model.predict(X)[0])
    proba = None
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(X)[0]
        proba = {c: float(p[list(model.classes_).index(c)]) if c in model.classes_ else 0.0 for c in CLASS_NAMES}
    metrics = cls["results"].set_index("Model").loc[model_name].to_dict()
    return {"label": label, "range": CLASS_RANGES[label], "proba": proba, "metrics": metrics}
