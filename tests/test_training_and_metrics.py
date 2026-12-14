import numpy as np
import pandas as pd

from src.evaluation.metrics import calculate_metrics
from src.training.pipelines import build_pipeline, select_candidate


def test_training_pipeline_uses_numeric_and_text_features():
    n = 36
    frame = pd.DataFrame({"url_length": np.arange(n), "text_word_count": np.arange(n) % 8})
    texts = ["đăng nhập tài khoản" if i % 2 else "trang thông tin dịch vụ" for i in range(n)]
    frame["visible_text"] = texts
    y = np.array([i % 2 for i in range(n)])
    model = build_pipeline("LogisticRegression", "ALL_FEATURES", frame.drop(columns="visible_text"))
    model.fit(frame, y)
    pred = model.predict(frame)
    assert len(pred) == n


def test_training_does_not_encode_dom_format_missingness():
    features = pd.DataFrame({"dom_node_count": [1, 2, 3], "dom_truncated": [0.0, 1.0, np.nan]})
    model = build_pipeline("LogisticRegression", "DOM_ONLY", features)
    preprocess = model.named_steps["preprocess"]
    numeric_columns = preprocess.transformers[0][2]
    assert "dom_truncated" not in numeric_columns
    assert preprocess.transformers[0][1].named_steps["impute"].add_indicator is False


def test_evaluation_reports_phishing_false_negatives():
    metrics = calculate_metrics([0, 0, 1, 1], [0, 1, 0, 1], [0.1, 0.7, 0.4, 0.9])
    assert metrics["fn"] == 1
    assert metrics["fp"] == 1
    assert metrics["recall_phishing"] == .5


def test_final_selection_excludes_dom_format_confounded_groups():
    comparison = pd.DataFrame([
        {"feature_group": "ALL_FEATURES", "model": "LogisticRegression", "oof_macro_f1": .99},
        {"feature_group": "URL_HTML", "model": "LogisticRegression", "oof_macro_f1": .92},
        {"feature_group": "TEXT_ONLY", "model": "LinearSVM", "oof_macro_f1": .89},
    ])
    assert select_candidate(comparison)["feature_group"] == "URL_HTML"
