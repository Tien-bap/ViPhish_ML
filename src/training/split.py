from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold


def group_holdout_indices(y, groups, test_size: float = 0.22, seed: int = 42, candidates: int = 3000):
    """Choose a deterministic grouped holdout by label balance and size only.

    Candidate selection does not inspect any model scores or feature values.
    """
    y = np.asarray(y, dtype=int)
    groups = np.asarray(groups)
    splitter = GroupShuffleSplit(n_splits=candidates, test_size=test_size, random_state=seed)
    target_rate = float(np.mean(y))
    best = None
    best_score = float("inf")
    for train, test in splitter.split(np.zeros(len(y)), y, groups):
        if len(set(y[train])) != 2 or len(set(y[test])) != 2:
            continue
        ratio_error = abs(len(test) / len(y) - test_size)
        rate_error = abs(float(np.mean(y[test])) - target_rate)
        score = ratio_error * 2 + rate_error
        if score < best_score:
            best, best_score = (train, test), score
    if best is None:
        raise ValueError("Cannot create grouped train/test split containing both labels")
    train, test = best
    overlap = set(groups[train]) & set(groups[test])
    if overlap:
        raise AssertionError(f"Group leakage in holdout: {sorted(overlap)[:5]}")
    return train, test, {"seed": seed, "test_size_target": test_size, "selection_criterion": "grouped holdout size and class-rate balance only", "candidate_splits": candidates,
                         "train_samples": len(train), "test_samples": len(test),
                         "train_class_counts": {str(c): int((y[train] == c).sum()) for c in (0, 1)},
                         "test_class_counts": {str(c): int((y[test] == c).sum()) for c in (0, 1)},
                         "train_groups": len(set(groups[train])), "test_groups": len(set(groups[test])),
                         "group_overlap": 0, "class_rate_test": float(np.mean(y[test]))}


def grouped_cv_splits(y_train, groups_train, max_splits: int = 5, seed: int = 42):
    """Return folds with both labels in validation and training partitions."""
    y_train, groups_train = np.asarray(y_train), np.asarray(groups_train)
    group_label_counts = {label: len(set(groups_train[y_train == label])) for label in (0, 1)}
    n_splits = min(max_splits, min(group_label_counts.values()))
    if n_splits < 2:
        raise ValueError(f"Too few independent groups per class for grouped CV: {group_label_counts}")
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for tr, va in cv.split(np.zeros(len(y_train)), y_train, groups_train):
        if len(set(y_train[tr])) < 2 or len(set(y_train[va])) < 2:
            continue
        if set(groups_train[tr]) & set(groups_train[va]):
            raise AssertionError("Group leakage in CV fold")
        folds.append((tr, va))
    if len(folds) < 2:
        raise ValueError(f"Insufficient valid group-aware CV folds (found {len(folds)})")
    return folds, {"requested_folds": max_splits, "used_folds": len(folds),
                   "independent_groups_by_class": {str(k): v for k, v in group_label_counts.items()},
                   "group_overlap_per_fold": [0 for _ in folds]}
