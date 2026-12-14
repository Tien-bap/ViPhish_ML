"""Audit-oriented metrics and group bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)


def research_metrics(y_true, probability, threshold: float = 0.5):
    y_true = np.asarray(y_true, dtype=int)
    probability = np.asarray(probability, dtype=float)
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    negatives = tn + fp
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "precision_phishing": float(precision_score(y_true, prediction, zero_division=0)),
        "recall_phishing": float(recall_score(y_true, prediction, zero_division=0)),
        "f1_phishing": float(f1_score(y_true, prediction, zero_division=0)),
        "macro_f1": float(f1_score(y_true, prediction, average="macro", zero_division=0)),
        "pr_auc_average_precision": float(average_precision_score(y_true, probability)),
        "roc_auc": float(roc_auc_score(y_true, probability)) if len(np.unique(y_true)) == 2 else float("nan"),
        "fpr": float(fp / negatives) if negatives else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "threshold": float(threshold),
    }


def group_bootstrap_ci(y_true, probability, groups, metric="macro_f1", repetitions=1000, seed=42):
    """Percentile 95% CI by resampling entire leakage groups, not individual pages."""
    y_true, probability, groups = np.asarray(y_true), np.asarray(probability), np.asarray(groups)
    unique = np.unique(groups)
    by_group = {group: np.flatnonzero(groups == group) for group in unique}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repetitions):
        draw = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([by_group[group] for group in draw])
        if len(np.unique(y_true[indices])) < 2:
            continue
        values.append(research_metrics(y_true[indices], probability[indices])[metric])
    if not values:
        return {"low": None, "high": None, "valid_replicates": 0, "method": "group bootstrap percentile 95%"}
    low, high = np.quantile(values, [0.025, 0.975])
    return {"low": float(low), "high": float(high), "valid_replicates": len(values),
            "method": "group bootstrap percentile 95%", "groups": len(unique), "replicates": repetitions}
