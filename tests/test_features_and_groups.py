from src.dataset.duplicates import detect_duplicates_and_groups
from src.analysis.eda import _bh_adjust
from src.features.extract import _dom_features, _preorder_depth, extract_features
from src.training.split import group_holdout_indices, grouped_cv_splits


def test_flat_preorder_dom_depth():
    rows = [{"tag": "html", "children": 2}, {"tag": "head", "children": 0},
            {"tag": "body", "children": 1}, {"tag": "form", "children": 1},
            {"tag": "input", "children": 0}]
    assert _preorder_depth(rows) == 4


def test_bh_adjust_handles_degenerate_nan_p_values():
    adjusted = _bh_adjust([0.01, float("nan"), 0.5])
    assert all(0.0 <= value <= 1.0 for value in adjusted)
    assert adjusted[1] == 1.0


def test_dom_json_form_password_uses_preorder_nesting():
    from src.features.extract import _preorder_form_password_count
    rows = [{"tag": "html", "attributes": {}, "children": 1},
            {"tag": "form", "attributes": {}, "children": 1},
            {"tag": "input", "attributes": {"type": "password"}, "children": 0},
            {"tag": "form", "attributes": {}, "children": 0}]
    assert _preorder_form_password_count(rows) == 1


def test_static_features_cover_json_and_html_dom():
    samples = [{"sample_id": 1, "url": "https://login.example.test/auth?continue=x",
                "html": '<form><input type="password"><a href="https://other.test">help</a></form>',
                "dom": {"title": "x", "meta": [], "forms": [],
                        "inputs": [{"tag": "input", "attributes": {"type": "password"}}],
                        "links": [], "buttons": [], "iframes": [], "visible_text": "Đăng nhập tài khoản",
                        "structure": [{"tag": "html", "attributes": {}, "children": 1},
                                      {"tag": "input", "attributes": {"type": "password"}, "children": 0}],
                        "truncated": False}, "visible_text": "Đăng nhập tài khoản"}]
    frame = extract_features(samples)
    assert frame.loc[1, "url_https"] == 1
    assert frame.loc[1, "html_password_input_count"] == 1
    assert frame.loc[1, "html_external_link_count"] == 1
    assert frame.loc[1, "dom_node_count"] == 2
    assert frame.loc[1, "text_has_vietnamese_indicator"] == 1
    assert not any(name in frame.columns for name in ("url", "label", "collection_id"))


def test_duplicate_groups_join_shared_domain_and_exact_content():
    hashes = {"source_html": "a", "rendered_dom": "b", "visible_text": "c", "screenshot": "x"}
    samples = [
        {"sample_id": 1, "domain_group": "example.test", "url": "https://a.example.test/",
         "label": "SAFE", "artifact_hashes": dict(hashes), "html": "<html>" + "safe page " * 40 + "</html>", "visible_text": "safe page " * 40},
        {"sample_id": 2, "domain_group": "example.test", "url": "https://b.example.test/",
         "label": "SAFE", "artifact_hashes": dict(hashes), "html": "<html>different" + " content" * 50 + "</html>", "visible_text": "other content " * 40},
        {"sample_id": 3, "domain_group": "elsewhere.test", "url": "https://elsewhere.test/",
         "label": "PHISHING", "artifact_hashes": {"source_html": "new-html", "rendered_dom": "new-dom", "visible_text": "new", "screenshot": "x"}, "html": "<html><head><title>x</title></head><body><main><nav><a href='/'>x</a></nav><section><article><h1>new</h1><p>" + "document " * 50 + "</p></article></section></main></body></html>", "visible_text": "new independent document " * 20},
    ]
    result = detect_duplicates_and_groups(samples)
    assert result["group_for_sample"][1] == result["group_for_sample"][2]
    assert result["group_for_sample"][1] != result["group_for_sample"][3]


def test_group_holdout_and_cv_never_split_groups():
    y = [0, 0, 1, 1] * 10
    groups = [f"group-{i // 2}" for i in range(len(y))]
    train, test, summary = group_holdout_indices(y, groups, test_size=.25, candidates=100, seed=7)
    assert not set(groups[i] for i in train) & set(groups[i] for i in test)
    assert summary["group_overlap"] == 0
    folds, info = grouped_cv_splits([y[i] for i in train], [groups[i] for i in train], max_splits=3)
    assert len(folds) >= 2
    for tr, va in folds:
        assert not set(groups[train[i]] for i in tr) & set(groups[train[i]] for i in va)
