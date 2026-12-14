"""Model E: grouped out-of-fold probability stacking with a LogisticRegression meta learner."""
from __future__ import annotations

import inspect
import numpy as np
from sklearn.linear_model import LogisticRegression

BASE_COLUMNS = ("A_URL_XGBoost", "B_URL_HTML_XGBoost", "C_TFIDF_LateFusion", "D_PhoBERT_Multi_LateFusion")


def fit_stacking_meta(oof_probabilities, y, feature_names=BASE_COLUMNS):
    values = np.asarray(oof_probabilities, dtype=float)
    y = np.asarray(y, dtype=int)
    if values.ndim != 2 or values.shape != (len(y), len(feature_names)):
        raise ValueError("OOF probability matrix does not match labels and base model names")
    if not np.isfinite(values).all():
        raise ValueError("Stacking meta learner received missing or non-finite OOF values")
    params = {"class_weight": "balanced", "solver": "lbfgs", "max_iter": 2000, "random_state": 42}
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        params["alpha"] = 1.0
    else:
        params["C"] = 1.0
    meta = LogisticRegression(**params)
    meta.fit(values, y)
    return meta


def stacking_probabilities(meta, base_probabilities):
    values = np.asarray(base_probabilities, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(BASE_COLUMNS):
        raise ValueError("Expected exactly four base probability columns for complete A–D stacking")
    return meta.predict_proba(values)[:, 1]
