import numpy as np
import pandas as pd
import pytest

from src.evaluation.research_metrics import group_bootstrap_ci, research_metrics
from src.models.ensemble import BASE_COLUMNS, fit_stacking_meta, stacking_probabilities
from src.models.phobert import MAX_LENGTH, prepare_chunk_ids
from src.models.tfidf_lr import normalize_visible_text
from src.models.xgboost_research import feature_columns
from src.models.xgboost_research import fit_xgb
from src.models.tfidf_lr import fit_tfidf_lr, TEXT_CANDIDATES
from xgboost import XGBClassifier


def test_feature_selector_only_admits_requested_content_groups():
    frame = pd.DataFrame(columns=["url_length", "html_form_count", "dom_node_count", "text_word_count", "sample_id"])
    assert feature_columns(frame, ("url_",)) == ["url_length"]
    assert feature_columns(frame, ("url_", "html_")) == ["url_length", "html_form_count"]


def test_visible_text_normalization_preserves_vietnamese_unicode():
    assert normalize_visible_text("  Đăng  nhập\nTài khoản  ") == "Đăng nhập Tài khoản"


def test_chunker_reserves_special_tokens_and_caps_multi_chunk_count():
    class ToyTokenizer:
        pad_token_id = 1
        def num_special_tokens_to_add(self, pair=False): return 2
        def encode(self, text, add_special_tokens=False): return list(range(600))
        def build_inputs_with_special_tokens(self, ids): return [0, *ids, 2]

    tokenizer = ToyTokenizer()
    first = prepare_chunk_ids(["long"], tokenizer, "first")
    multi = prepare_chunk_ids(["long"], tokenizer, "multi", max_chunks=3)
    assert len(first[0]) == 1
    assert len(multi[0]) == 3
    assert all(len(chunk) <= MAX_LENGTH for chunk in multi[0])


def test_stacking_requires_four_oof_base_columns_and_trains_on_given_rows():
    y = np.array([0, 1] * 15)
    oof = np.column_stack([np.linspace(.1, .9, len(y)), np.tile([.2, .8], 15),
                           np.tile([.3, .7], 15), np.tile([.15, .85], 15)])
    meta = fit_stacking_meta(oof, y)
    assert len(BASE_COLUMNS) == 4
    assert stacking_probabilities(meta, oof[:3]).shape == (3,)
    with pytest.raises(ValueError):
        stacking_probabilities(meta, oof[:, :3])


def test_metrics_and_group_bootstrap_are_reproducible():
    y = np.array([0, 1, 0, 1, 0, 1])
    p = np.array([.1, .8, .7, .2, .3, .9])
    groups = np.array(["a", "a", "b", "c", "d", "e"])
    metrics = research_metrics(y, p)
    assert metrics["tn"] + metrics["fp"] + metrics["fn"] + metrics["tp"] == len(y)
    ci_a = group_bootstrap_ci(y, p, groups, repetitions=40, seed=13)
    ci_b = group_bootstrap_ci(y, p, groups, repetitions=40, seed=13)
    assert ci_a == ci_b


def test_xgboost_and_tfidf_branches_fit_real_estimators():
    x = pd.DataFrame({"url_length": [10, 20, 30, 40, 50, 60], "url_https": [1, 0, 1, 0, 1, 0]})
    y = np.array([0, 1, 0, 1, 0, 1])
    xgb, _ = fit_xgb(x, y, {"n_estimators": 5, "max_depth": 2, "learning_rate": .1,
                            "subsample": 1.0, "colsample_bytree": 1.0,
                            "min_child_weight": 1, "reg_lambda": 1.0,
                            "scale_pos_weight_multiplier": 1.0})
    assert isinstance(xgb.named_steps["classifier"], XGBClassifier)
    texts = ["đăng nhập tài khoản", "tin tức chính thức", "mật khẩu xác minh", "bài viết tin tức",
             "ngân hàng đăng nhập", "thời tiết hôm nay"]
    tfidf = fit_tfidf_lr(texts, y, TEXT_CANDIDATES[0])
    assert tfidf.predict_proba(texts).shape == (6, 2)
