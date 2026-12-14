"""Shared train-fold-only XGBoost preprocessing and grouped tuning."""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.training.split import grouped_cv_splits

RANDOM_SEED = 42
XGB_CANDIDATES = (
    {"n_estimators": 100, "max_depth": 2, "learning_rate": 0.05, "subsample": 0.80,
     "colsample_bytree": 0.80, "min_child_weight": 1, "reg_lambda": 1.0, "scale_pos_weight_multiplier": 1.00},
    {"n_estimators": 160, "max_depth": 2, "learning_rate": 0.03, "subsample": 1.00,
     "colsample_bytree": 1.00, "min_child_weight": 3, "reg_lambda": 2.0, "scale_pos_weight_multiplier": 1.00},
    {"n_estimators": 120, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.80,
     "colsample_bytree": 1.00, "min_child_weight": 1, "reg_lambda": 1.0, "scale_pos_weight_multiplier": 0.75},
    {"n_estimators": 160, "max_depth": 3, "learning_rate": 0.08, "subsample": 1.00,
     "colsample_bytree": 0.80, "min_child_weight": 3, "reg_lambda": 5.0, "scale_pos_weight_multiplier": 1.25},
)


def feature_columns(frame: pd.DataFrame, prefixes: tuple[str, ...]) -> list[str]:
    """Select only content-derived numeric URL/HTML fields."""
    cols = [str(c) for c in frame.columns if any(str(c).startswith(p) for p in prefixes)]
    if not cols:
        raise ValueError(f"No numeric features for prefixes {prefixes}")
    forbidden = ("dom_", "text_", "sample_id", "visible_text")
    if any(any(c.startswith(p) for p in forbidden) for c in cols):
        raise AssertionError("Non-URL/HTML feature entered an XGBoost model")
    return cols


def build_xgb_pipeline(y_train, config: dict, random_state: int = RANDOM_SEED) -> Pipeline:
    y_train = np.asarray(y_train, dtype=int)
    positive = max(int((y_train == 1).sum()), 1)
    negative = int((y_train == 0).sum())
    params = {k: v for k, v in config.items() if k != "scale_pos_weight_multiplier"}
    params.update({
        "scale_pos_weight": (negative / positive) * float(config.get("scale_pos_weight_multiplier", 1.0)),
        "objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist",
        "n_jobs": 4, "random_state": random_state, "verbosity": 0,
    })
    return Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=False)),
                     ("classifier", XGBClassifier(**params))])


def fit_xgb(frame: pd.DataFrame, y, config: dict, random_state: int = RANDOM_SEED):
    model = build_xgb_pipeline(y, config, random_state=random_state)
    started = time.perf_counter()
    model.fit(frame, np.asarray(y, dtype=int))
    return model, time.perf_counter() - started


def tune_xgb(frame: pd.DataFrame, y, groups, candidates=None, seed: int = RANDOM_SEED):
    """Tune by pooled grouped OOF Macro-F1 using only the caller's training rows."""
    y, groups = np.asarray(y, dtype=int), np.asarray(groups)
    candidates = tuple(candidates or XGB_CANDIDATES)
    folds, fold_info = grouped_cv_splits(y, groups, max_splits=2, seed=seed)
    scores = []
    for candidate_id, config in enumerate(candidates):
        truth, probability = [], []
        for fold_id, (tr, va) in enumerate(folds):
            model, _ = fit_xgb(frame.iloc[tr], y[tr], config, random_state=seed + fold_id)
            probability.extend(model.predict_proba(frame.iloc[va])[:, 1].tolist())
            truth.extend(y[va].tolist())
        pred = (np.asarray(probability) >= 0.5).astype(int)
        scores.append({"candidate_id": candidate_id, "macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0)),
                       "config": dict(config)})
    best = max(scores, key=lambda row: (row["macro_f1"], -row["candidate_id"]))
    return dict(best["config"]), {"fold_info": fold_info, "candidate_scores": scores}
