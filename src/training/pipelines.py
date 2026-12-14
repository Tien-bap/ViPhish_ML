from __future__ import annotations

from pathlib import Path
import inspect

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

from src.evaluation.metrics import calculate_metrics
from src.features.extract import FEATURE_GROUPS
from src.training.split import grouped_cv_splits

RANDOM_SEED = 42
TEXT_COLUMN = "visible_text"
MODEL_EXCLUDED_NUMERIC_FEATURES = frozenset({"dom_truncated"})
SELECTION_ELIGIBLE_GROUPS = frozenset({"URL_ONLY", "HTML_ONLY", "TEXT_ONLY", "URL_HTML"})


def model_names():
    return ("Dummy", "LogisticRegression", "RandomForest", "LinearSVM", "GradientBoosting")


def _preprocessor(feature_group: str, numeric_features: pd.DataFrame):
    families = FEATURE_GROUPS[feature_group]
    numeric = [c for c in numeric_features.columns
               if c not in MODEL_EXCLUDED_NUMERIC_FEATURES
               and any(c.startswith(f"{family}_") for family in families)]
    transformers = []
    if numeric:
        numeric_pipe = Pipeline([
            # Missingness itself can encode DOM artifact format in this dataset.
            # Do not add indicators; the format-specific dom_truncated field is excluded above.
            ("impute", SimpleImputer(strategy="median", add_indicator=False)),
            ("scale", StandardScaler(with_mean=False)),
        ])
        transformers.append(("numeric", numeric_pipe, numeric))
    has_text = "text" in families
    if has_text:
        text_union = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.98,
                                     max_features=12000, sublinear_tf=True, strip_accents=None,
                                     dtype=np.float32)),
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2,
                                     max_features=20000, sublinear_tf=True,
                                     dtype=np.float32)),
        ])
        transformers.append(("visible_text_tfidf", text_union, TEXT_COLUMN))
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.25,
                             verbose_feature_names_out=True), numeric, has_text


def build_pipeline(model_name: str, feature_group: str, numeric_features: pd.DataFrame) -> Pipeline:
    preprocess, numeric, has_text = _preprocessor(feature_group, numeric_features)
    if model_name == "Dummy":
        estimator = DummyClassifier(strategy="prior")
        steps = [("preprocess", preprocess), ("classifier", estimator)]
    elif model_name == "LogisticRegression":
        logistic_params = {"max_iter": 2500, "class_weight": "balanced",
                           "solver": "auto", "random_state": RANDOM_SEED}
        if "alpha" in inspect.signature(LogisticRegression).parameters:
            logistic_params["alpha"] = 1.0
        else:
            logistic_params["C"] = 1.0
        estimator = LogisticRegression(**logistic_params)
        steps = [("preprocess", preprocess), ("classifier", estimator)]
    elif model_name == "RandomForest":
        estimator = RandomForestClassifier(n_estimators=250, max_features="sqrt", min_samples_leaf=2,
                                           class_weight="balanced_subsample", n_jobs=1,
                                           random_state=RANDOM_SEED)
        steps = [("preprocess", preprocess), ("classifier", estimator)]
    elif model_name == "LinearSVM":
        estimator = LinearSVC(C=1.0, class_weight="balanced", random_state=RANDOM_SEED,
                              max_iter=10000, tol=1e-4, dual="auto")
        steps = [("preprocess", preprocess), ("classifier", estimator)]
    elif model_name == "GradientBoosting":
        estimator = GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=2,
                                               min_samples_leaf=3, random_state=RANDOM_SEED)
        steps = [("preprocess", preprocess)]
        if has_text:
            steps.append(("reduce", TruncatedSVD(n_components=20, n_iter=5, random_state=RANDOM_SEED)))
        steps.append(("classifier", estimator))
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return Pipeline(steps)


def _model_input(features: pd.DataFrame, texts: list[str]) -> pd.DataFrame:
    result = features.copy()
    result[TEXT_COLUMN] = texts
    return result


def _scores(model, x) -> tuple[np.ndarray, np.ndarray]:
    pred = model.predict(x)
    classifier = model.named_steps["classifier"]
    if hasattr(classifier, "predict_proba"):
        score = model.predict_proba(x)[:, 1]
    else:
        score = model.decision_function(x)
    return np.asarray(pred), np.asarray(score)


def _fit_model(model, x, y):
    if isinstance(model.named_steps["classifier"], GradientBoostingClassifier):
        weights = compute_sample_weight(class_weight="balanced", y=np.asarray(y))
        return model.fit(x, y, classifier__sample_weight=weights)
    return model.fit(x, y)


def select_candidate(comparison: pd.DataFrame) -> pd.Series:
    eligible = comparison[comparison["feature_group"].isin(SELECTION_ELIGIBLE_GROUPS)]
    if eligible.empty:
        raise ValueError("No candidate remains after excluding DOM-format-confounded groups")
    return eligible.iloc[0]


def train_compare(features: pd.DataFrame, texts: list[str], y, groups,
                  train_indices: np.ndarray, cv_splits=None) -> tuple[pd.DataFrame, dict]:
    y, groups = np.asarray(y, dtype=int), np.asarray(groups)
    if cv_splits is None:
        cv_splits, cv_info = grouped_cv_splits(y[train_indices], groups[train_indices], max_splits=5)
    else:
        cv_info = {"used_folds": len(cv_splits)}
    x_all = _model_input(features, texts)
    records = []
    fold_records = []
    for feature_group in FEATURE_GROUPS:
        for model_name in model_names():
            oof_true, oof_pred, oof_score = [], [], []
            fold_metrics = []
            for fold_id, (local_train, local_valid) in enumerate(cv_splits, start=1):
                tr, va = train_indices[local_train], train_indices[local_valid]
                model = build_pipeline(model_name, feature_group, features)
                _fit_model(model, x_all.iloc[tr], y[tr])
                pred, score = _scores(model, x_all.iloc[va])
                metrics = calculate_metrics(y[va], pred, score)
                fold_metrics.append(metrics)
                fold_records.append({"feature_group": feature_group, "model": model_name,
                                     "fold": fold_id, **metrics})
                oof_true.extend(y[va].tolist()); oof_pred.extend(pred.tolist()); oof_score.extend(score.tolist())
            pooled = calculate_metrics(oof_true, oof_pred, oof_score)
            row = {"feature_group": feature_group, "model": model_name,
                   **{f"oof_{k}": v for k, v in pooled.items()}}
            for metric in ("macro_f1", "recall_phishing", "pr_auc_average_precision"):
                vals = [f[metric] for f in fold_metrics]
                row[f"fold_{metric}_mean"] = float(np.mean(vals))
                row[f"fold_{metric}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            records.append(row)
    comparison = pd.DataFrame(records).sort_values(
        ["oof_macro_f1", "oof_recall_phishing", "oof_pr_auc_average_precision"], ascending=False)
    folds = pd.DataFrame(fold_records)
    cv_info["fold_metrics"] = folds.to_dict(orient="records")
    return comparison, {"cv_info": cv_info, "fold_metrics": folds}


def fit_and_evaluate_best(comparison: pd.DataFrame, features: pd.DataFrame, texts: list[str], y,
                          train_indices, test_indices, samples, out_dir: str | Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    winner = select_candidate(comparison)
    feature_group, model_name = winner["feature_group"], winner["model"]
    y, train_indices, test_indices = np.asarray(y), np.asarray(train_indices), np.asarray(test_indices)
    x_all = _model_input(features, texts)
    final_model = build_pipeline(model_name, feature_group, features)
    _fit_model(final_model, x_all.iloc[train_indices], y[train_indices])
    pred, score = _scores(final_model, x_all.iloc[test_indices])
    metrics = calculate_metrics(y[test_indices], pred, score)
    by_id = {s["sample_id"]: s for s in samples}
    predictions = []
    for index, prediction, confidence in zip(test_indices, pred, score):
        sample = by_id[int(features.index[index])]
        predictions.append({"sample_id": sample["sample_id"], "url": sample["url"],
                            "true_label": sample["label"],
                            "predicted_label": "PHISHING" if prediction == 1 else "SAFE",
                            "decision_score": float(confidence),
                            "error_type": ("FALSE_NEGATIVE" if sample["binary_label"] == 1 and prediction == 0 else
                                           "FALSE_POSITIVE" if sample["binary_label"] == 0 and prediction == 1 else "CORRECT")})
    pred_df = pd.DataFrame(predictions)
    pred_df.to_csv(out_dir / "final_test_predictions.csv", index=False)
    errors = pred_df[pred_df.error_type != "CORRECT"].copy()
    errors.to_csv(out_dir / "final_test_errors.csv", index=False)
    metrics.update({"feature_group": feature_group, "model": model_name,
                    "selection_metric": "highest grouped out-of-fold Macro-F1 among non-DOM groups; ties broken by phishing recall then PR-AUC. DOM groups are exploratory because DOM_HTML format perfectly predicts the positive class in this dataset.",
                    "selection_cv_macro_f1": float(winner["oof_macro_f1"]),
                    "test_sample_count": int(len(test_indices)),
                    "false_negative_sample_ids": pred_df.loc[pred_df.error_type == "FALSE_NEGATIVE", "sample_id"].astype(int).tolist(),
                    "false_positive_sample_ids": pred_df.loc[pred_df.error_type == "FALSE_POSITIVE", "sample_id"].astype(int).tolist()})
    joblib.dump(final_model, out_dir / "selected_model.joblib", compress=3)
    names, values = _feature_importance(final_model)
    importance = pd.DataFrame({"feature": names, "importance_signed_or_gain": values})
    importance["absolute_importance"] = importance["importance_signed_or_gain"].abs()
    importance.sort_values("absolute_importance", ascending=False).head(100).to_csv(out_dir / "top_model_features.csv", index=False)
    return {"metrics": metrics, "predictions": pred_df, "errors": errors,
            "selected_model": f"{feature_group} / {model_name}",
            "test_confusion_matrix": [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]}


def _feature_importance(model):
    classifier = model.named_steps["classifier"]
    if "reduce" in model.named_steps:
        if hasattr(classifier, "feature_importances_"):
            values = classifier.feature_importances_.ravel()
            return [f"SVD_component_{i}" for i in range(len(values))], [float(v) for v in values]
    try:
        names = model.named_steps["preprocess"].get_feature_names_out()
    except Exception:
        names = None
    if hasattr(classifier, "coef_"):
        values = classifier.coef_.ravel()
    elif hasattr(classifier, "feature_importances_"):
        values = classifier.feature_importances_.ravel()
    else:
        return [], []
    if names is None or len(names) != len(values):
        names = [f"feature_{i}" for i in range(len(values))]
    return [str(n) for n in names], [float(v) for v in values]
