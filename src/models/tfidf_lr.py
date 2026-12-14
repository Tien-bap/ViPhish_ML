"""Model C's Vietnamese visible-text branch: fold-local TF-IDF + LogisticRegression."""
from __future__ import annotations

import re
import unicodedata
import inspect

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

TEXT_CANDIDATES = (
    {"name": "word_char_default", "word_ngram": (1, 2), "char_ngram": (3, 5), "min_df": 1,
     "max_features": 30000, "sublinear_tf": True, "C": 1.0},
    {"name": "word_only_regularized", "word_ngram": (1, 2), "char_ngram": None, "min_df": 1,
     "max_features": 20000, "sublinear_tf": True, "C": 0.5},
    {"name": "word_char_min_df2", "word_ngram": (1, 2), "char_ngram": (3, 4), "min_df": 2,
     "max_features": 15000, "sublinear_tf": False, "C": 2.0},
    {"name": "word_char_c10", "word_ngram": (1, 3), "char_ngram": (3, 5), "min_df": 1,
     "max_features": 40000, "sublinear_tf": True, "C": 10.0},
)


def normalize_visible_text(value: str) -> str:
    """Normalize Unicode and whitespace only; preserve Vietnamese diacritics."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(value or ""))).strip()


def build_tfidf_lr(config: dict, random_state: int = 42) -> Pipeline:
    transformers = [("word", TfidfVectorizer(
        analyzer="word", ngram_range=tuple(config["word_ngram"]), min_df=int(config["min_df"]),
        max_features=int(config["max_features"]), sublinear_tf=bool(config["sublinear_tf"]),
        lowercase=True, strip_accents=None, dtype=np.float32, token_pattern=r"(?u)\b\w+\b"))]
    if config.get("char_ngram"):
        transformers.append(("char", TfidfVectorizer(
            analyzer="char", ngram_range=tuple(config["char_ngram"]), min_df=int(config["min_df"]),
            max_features=int(config["max_features"]), sublinear_tf=bool(config["sublinear_tf"]),
            lowercase=True, strip_accents=None, dtype=np.float32)))
    logistic_params = {"class_weight": "balanced", "max_iter": 3000,
                       "solver": "lbfgs", "random_state": random_state}
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        logistic_params["alpha"] = 1.0 / float(config["C"])
    else:
        logistic_params["C"] = float(config["C"])
    return Pipeline([
        ("tfidf", FeatureUnion(transformer_list=transformers, n_jobs=1)),
        ("classifier", LogisticRegression(**logistic_params)),
    ])


def fit_tfidf_lr(texts, y, config: dict, random_state: int = 42):
    model = build_tfidf_lr(config, random_state=random_state)
    model.fit([normalize_visible_text(t) for t in texts], np.asarray(y, dtype=int))
    return model


def tune_tfidf_lr(texts, y, groups, seed: int = 42):
    from sklearn.metrics import f1_score
    from src.training.split import grouped_cv_splits
    y, groups = np.asarray(y, dtype=int), np.asarray(groups)
    folds, fold_info = grouped_cv_splits(y, groups, max_splits=2, seed=seed)
    records = []
    for idx, cfg in enumerate(TEXT_CANDIDATES):
        truth, scores = [], []
        for fold_id, (tr, va) in enumerate(folds):
            model = fit_tfidf_lr([texts[i] for i in tr], y[tr], cfg, random_state=seed + fold_id)
            scores.extend(model.predict_proba([normalize_visible_text(texts[i]) for i in va])[:, 1].tolist())
            truth.extend(y[va].tolist())
        pred = (np.asarray(scores) >= 0.5).astype(int)
        records.append({"candidate_id": idx, "config": dict(cfg),
                        "macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0))})
    best = max(records, key=lambda row: (row["macro_f1"], -row["candidate_id"]))
    return dict(best["config"]), {"fold_info": fold_info, "candidate_scores": records}
