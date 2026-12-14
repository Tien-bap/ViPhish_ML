from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import sklearn

from src.analysis.eda import run_eda
from src.dataset.duplicates import detect_duplicates_and_groups
from src.dataset.loader import (EXPECTED_DATASET_SHA256, load_dataset, sha256_file)
from src.evaluation.metrics import calculate_metrics
from src.features.extract import FEATURE_GROUPS, extract_features, raw_texts
from src.training.pipelines import fit_and_evaluate_best, train_compare
from src.training.split import group_holdout_indices, grouped_cv_splits

ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS_DIR = Path.home() / "Downloads"
LOCAL_ZIP = ROOT / "data/raw/ViPhish_ML_Dataset_20261209T164917Z.zip"
OUTPUTS = {
    "processed": ROOT / "data/processed", "features": ROOT / "data/features",
    "reports": ROOT / "reports", "tables": ROOT / "reports/tables",
    "figures": ROOT / "reports/figures", "experiments": ROOT / "reports/experiments",
    "models": ROOT / "models",
}


def _json_default(value):
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return float(value)
    if isinstance(value, (np.ndarray,)): return value.tolist()
    if isinstance(value, Path): return str(value)
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")


def dataset_path(override: str | None = None) -> Path:
    if override:
        return Path(override).expanduser().resolve()
    download_candidates = sorted(DOWNLOADS_DIR.glob("ViPhish_ML_Dataset_*.zip")) if DOWNLOADS_DIR.exists() else []
    for candidate in download_candidates:
        if sha256_file(candidate) == EXPECTED_DATASET_SHA256:
            return candidate
    if LOCAL_ZIP.exists():
        digest = sha256_file(LOCAL_ZIP)
        if digest == EXPECTED_DATASET_SHA256:
            return LOCAL_ZIP
        raise RuntimeError(f"Project raw ZIP SHA-256 mismatch: expected {EXPECTED_DATASET_SHA256}, got {digest}")
    if download_candidates:
        mismatches = ", ".join(f"{p.name}={sha256_file(p)}" for p in download_candidates)
        raise RuntimeError(f"No matching Downloads ZIP; expected {EXPECTED_DATASET_SHA256}; found {mismatches}")
    raise FileNotFoundError(
        f"Dataset ZIP not found in {DOWNLOADS_DIR} or {LOCAL_ZIP}; pass --dataset"
    )


def load_and_extract(path: Path):
    bundle = load_dataset(path)
    features = extract_features(bundle.samples)
    text = raw_texts(bundle.samples)
    return bundle, features, text


def _dataset_identity(bundle):
    if bundle.zip_sha256:
        return bundle.zip_sha256
    manifest_bytes = json.dumps(bundle.manifest, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(manifest_bytes).hexdigest()


def _write_feature_cache(bundle, features, texts):
    OUTPUTS["features"].mkdir(parents=True, exist_ok=True)
    matrix = features.copy()
    matrix["visible_text"] = texts
    matrix.to_csv(OUTPUTS["features"] / "features.csv", index=True)
    write_json(OUTPUTS["features"] / "features_source.json", {
        "dataset_identity": _dataset_identity(bundle), "feature_count": len(features.columns),
        "sample_count": len(features), "feature_schema_version": 2,
        "note": "CSV contains numeric content features and visible_text only; no review metadata is included."})


def _get_features(bundle):
    csv_path = OUTPUTS["features"] / "features.csv"
    source_path = OUTPUTS["features"] / "features_source.json"
    if csv_path.exists() and source_path.exists():
        source = json.loads(source_path.read_text(encoding="utf-8"))
        if source.get("dataset_identity") == _dataset_identity(bundle) and source.get("feature_schema_version") == 2:
            matrix = pd.read_csv(csv_path, index_col=0)
            expected_ids = [int(s["sample_id"]) for s in bundle.samples]
            if list(matrix.index.astype(int)) == expected_ids and "visible_text" in matrix:
                text = matrix.pop("visible_text").fillna("").astype(str).tolist()
                matrix.index = pd.Index(expected_ids, name="sample_id")
                return matrix, text
    features = extract_features(bundle.samples)
    texts = raw_texts(bundle.samples)
    _write_feature_cache(bundle, features, texts)
    return features, texts


def _get_duplicates(bundle):
    path = OUTPUTS["features"] / "leakage_groups.json"
    source_path = OUTPUTS["features"] / "duplicates_source.json"
    if path.exists() and source_path.exists():
        source = json.loads(source_path.read_text(encoding="utf-8"))
        if source.get("dataset_identity") == _dataset_identity(bundle) and source.get("algorithm_version") == 2:
            result = json.loads(path.read_text(encoding="utf-8"))
            result["group_for_sample"] = {int(k): v for k, v in result["group_for_sample"].items()}
            return result
    result = detect_duplicates_and_groups(bundle.samples)
    OUTPUTS["features"].mkdir(parents=True, exist_ok=True)
    write_json(path, result)
    pd.DataFrame(result["pairs"]).to_csv(OUTPUTS["features"] / "duplicate_pairs.csv", index=False)
    write_json(source_path, {"dataset_identity": _dataset_identity(bundle), "algorithm_version": 2,
                             "note": "Exact artifact, normalized URL, domain, near visible text, and near HTML structure."})
    return result


def _write_validation_report(bundle):
    v = bundle.validation
    summary = bundle.summary
    dom_by_label = pd.crosstab(
        pd.Series([s["dom_format"].upper() for s in bundle.samples], name="DOM format"),
        pd.Series([s["label"] for s in bundle.samples], name="Label"))
    dom_rows = "\n".join(
        f"| {index} | {int(row.get('PHISHING', 0))} | {int(row.get('SAFE', 0))} |"
        for index, row in dom_by_label.iterrows())
    download_candidates = sorted(DOWNLOADS_DIR.glob("ViPhish_ML_Dataset_*.zip")) if DOWNLOADS_DIR.exists() else []
    download_rows = "\n".join(
        f"- `{candidate}` SHA-256 `{sha256_file(candidate)}`"
        + (" (khớp expected, có thể dùng)." if sha256_file(candidate) == EXPECTED_DATASET_SHA256
           else " (không khớp expected; không import).")
        for candidate in download_candidates) or "- Không tìm thấy ZIP phù hợp trong `~/Downloads`."
    report = f"""# Dataset validation

## Nguồn và toàn vẹn

- Nguồn: `{bundle.zip_path}` ({v['source_type']}).
- SHA-256 ZIP: `{bundle.zip_sha256 or 'N/A: directory input; each referenced artifact was hashed'}`.
- Số byte nguồn: {bundle.zip_bytes:,}.
- SHA-256 expected: `{EXPECTED_DATASET_SHA256}`.
- ZIP candidate trong `~/Downloads`:
{download_rows}
- ZIP CRC: {v['zip_crc']}; entry trùng: {v['duplicate_entry_names']}.
- Tổng entry/file: {v['zip_entries']:,}; không giải nén khi đọc ZIP.
- Artifact payload SHA-256 đã xác minh: {v['artifact_payloads_hash_verified']:,}/{v['unique_artifact_payloads']:,} payload duy nhất.
- Tham chiếu artifact: {v['artifact_references']:,}; tham chiếu dùng lại: {v['reused_artifact_references']:,}.

## Mẫu và schema

- Mẫu đọc: {v['samples']}.
- Nhãn: PHISHING {v['labels'].get('PHISHING', 0)}; SAFE {v['labels'].get('SAFE', 0)}.
- Nhóm DOM: `{json.dumps(v['dom_formats'], ensure_ascii=False)}`.
- DOM format theo nhãn:

| DOM format | PHISHING | SAFE |
|---|---:|---:|
{dom_rows}
- Screenshot: `{json.dumps(v['screenshot_formats'], ensure_ascii=False)}`.
- Domain group duy nhất (offline heuristic): {v['unique_domains']}.
- Export summary completeness: `{json.dumps(summary.get('artifact_completeness', {}), ensure_ascii=False)}`.
- Hai sample quarantine vẫn không được đưa vào dataset ML.
- Nhãn Stage C, INCLUDE Stage D, metadata, ID, và binary mapping đã được đối chiếu.
- Tất cả artifact được đọc từ path trong manifest; shared blobs được xác minh theo SHA-256.
- HTML/JS chỉ được đọc dạng dữ liệu và parse tĩnh; không có website fetch hay script execution.

## Kết luận

Dataset hợp lệ cho EDA và thực nghiệm. `dom_truncated` thiếu ở 35 DOM HTML; do format này chỉ xuất hiện trong PHISHING, trường đó bị loại khỏi model. Không tạo missing-indicator. Các missing khác (nếu có trong tương lai) được impute bên trong từng train fold.
"""
    (OUTPUTS["reports"] / "dataset_validation.md").write_text(report, encoding="utf-8")


def run_validate(path):
    bundle = load_dataset(path)
    OUTPUTS["reports"].mkdir(parents=True, exist_ok=True)
    write_json(OUTPUTS["reports"] / "dataset_validation.json", bundle.validation)
    _write_validation_report(bundle)
    print(json.dumps(bundle.validation, ensure_ascii=False, indent=2, default=_json_default))


def run_extract(path):
    bundle, features, texts = load_and_extract(path)
    _write_feature_cache(bundle, features, texts)
    dup = _get_duplicates(bundle)
    print(f"Đã trích {len(features.columns)} đặc trưng số cho {len(features)} mẫu; {dup['pair_count']} cặp exact/near duplicate.")


def run_analyze(path):
    bundle = load_dataset(path)
    features, _ = _get_features(bundle)
    summary = run_eda(bundle.samples, features, ROOT / "reports")
    dup = _get_duplicates(bundle)
    write_json(OUTPUTS["reports"] / "experiments/duplicate_analysis.json", dup)
    pd.DataFrame(dup["pairs"]).to_csv(OUTPUTS["tables"] / "duplicate_pairs.csv", index=False)
    top_differences = "\n".join(
        f"| {row['feature']} | {row['phishing_median']:.3g} | {row['safe_median']:.3g} | {row['p_value_bh_adjusted_exploratory']:.3g} |"
        for row in summary["top_exploratory_differences"][:10])
    dom_format_table = "\n".join(
        f"| {fmt} | {counts.get('PHISHING', 0)} | {counts.get('SAFE', 0)} |"
        for fmt, counts in summary["dom_format_by_label"].items())
    eda_report = f"""# EDA report

## Phạm vi và phân bố

- {summary['sample_count']} mẫu: PHISHING {summary['class_distribution'].get('PHISHING', 0)}, SAFE {summary['class_distribution'].get('SAFE', 0)}.
- {summary['feature_count']} đặc trưng số tĩnh; text corpus dùng cho TF-IDF được xử lý riêng trong Pipeline.
- {summary['unique_domain_groups']} domain group theo heuristic suffix offline.
- Proxy ngôn ngữ là dấu tiếng Việt và lexicon đơn giản, không phải bộ nhận diện ngôn ngữ đã huấn luyện. Exporter ghi `UNKNOWN` cho ngôn ngữ của mọi mẫu.

DOM format theo nhãn:

| DOM format | PHISHING | SAFE |
|---|---:|---:|
{dom_format_table}

DOM HTML chỉ xuất hiện ở PHISHING trong bộ này; đây là nguồn confounding trực tiếp. Vì vậy, model bỏ `dom_truncated` (missing đúng trên DOM HTML) và không thêm missing-indicator. Các đặc trưng DOM khác vẫn được so sánh riêng; hiệu năng nhóm có DOM cần đọc thận trọng.

## Domain và nguồn thu thập

- Domain label-purity trung bình theo trọng số sample: {summary['domain_group_label_purity_sample_weighted']:.3f}.
- Mẫu nằm trên domain group chỉ có một nhãn: {summary['samples_on_single_label_domain_groups']}/{summary['sample_count']}.
- Domain group có cả hai nhãn: {summary['cross_label_domain_groups']}.
- Vì hostname/domain không được đưa trực tiếp làm feature, split theo domain/content family giảm rò rỉ cùng site. URL lexical counts, HTML template counts và class/domain concentration vẫn có thể phản ánh nguồn thu thập; đây là giới hạn của mẫu nhỏ, thuận tiện, không đại diện prevalence thực tế.

## So sánh mô tả

| Feature | Median PHISHING | Median SAFE | BH adjusted p (exploratory) |
|---|---:|---:|---:|
{top_differences}

Các p-value chỉ là so sánh mô tả có điều chỉnh BH, không được dùng để chọn feature/model và không chứng minh năng lực dự đoán hay quan hệ nhân quả.

## Duplicate / leakage

- Exact/near-duplicate pairs: {dup['pair_count']}.
- Leakage groups sau khi nối domain, URL/hash artifact và near content: {len(dup['groups'])}.
- Cross-label duplicate/content groups: {len(dup['cross_label_collisions'])}.
- Near HTML dựa trên chuỗi tag/attribute names (script payload/text bỏ qua); near visible text dùng character TF-IDF cosine ngưỡng {dup['text_similarity_threshold']}.

## Biểu đồ

Biểu đồ histogram/boxplot theo URL, HTML, form/password/script/link và visible text; domain bars và Spearman heatmap nằm trong `reports/figures/`. Các bảng đầy đủ nằm trong `reports/tables/`.
"""
    (OUTPUTS["reports"] / "eda_report.md").write_text(eda_report, encoding="utf-8")
    print(json.dumps({"eda": summary, "duplicate_summary": {
        "pair_count": dup["pair_count"], "group_count": len(dup["groups"]),
        "cross_label_collisions": dup["cross_label_collisions"],
        "largest_groups": dup["largest_groups"][:10]},}, ensure_ascii=False, indent=2, default=_json_default))


def _write_ml_experiment_report(bundle):
    report_dir = OUTPUTS["reports"]
    comparison = pd.read_csv(OUTPUTS["tables"] / "cv_model_comparison.csv")
    split = json.loads((OUTPUTS["experiments"] / "split.json").read_text(encoding="utf-8"))
    metrics = json.loads((OUTPUTS["experiments"] / "final_test_metrics.json").read_text(encoding="utf-8"))
    eda = json.loads((report_dir / "eda_summary.json").read_text(encoding="utf-8"))
    duplicates = json.loads((OUTPUTS["experiments"] / "duplicate_analysis.json").read_text(encoding="utf-8"))
    errors = pd.read_csv(OUTPUTS["models"] / "final_test_errors.csv")
    top_features = pd.read_csv(OUTPUTS["models"] / "top_model_features.csv")
    feature_source = json.loads((OUTPUTS["features"] / "features_source.json").read_text(encoding="utf-8"))
    eligible = comparison[comparison.feature_group.isin(["URL_ONLY", "HTML_ONLY", "TEXT_ONLY", "URL_HTML"])]
    best_overall_cv = comparison.iloc[0]
    best_eligible_cv = eligible.iloc[0]
    cv_table = "\n".join(
        f"| {row.feature_group} | {row.model} | {row.oof_macro_f1:.3f} | {row.oof_recall_phishing:.3f} | {row.oof_pr_auc_average_precision:.3f} | {row.oof_f1_phishing:.3f} |"
        for row in comparison.head(12).itertuples())
    feature_table = "\n".join(
        f"| {row.feature} | {row.importance_signed_or_gain:.5g} |"
        for row in top_features.head(15).itertuples()) or "| Không áp dụng/không có importance trực tiếp | |"
    error_rows = "\n".join(
        f"| {int(row.sample_id)} | {row.true_label} | {row.predicted_label} | {row.error_type} |"
        for row in errors.head(30).itertuples()) or "| Không có lỗi trên holdout | | | |"
    cm = metrics
    text = f"""# ViPhish-ML: báo cáo thực nghiệm

Ngày chạy: 2026-12-10. Dataset identity SHA-256: `{bundle.zip_sha256}`.

## 1. Mục tiêu và phạm vi

So sánh baseline phân loại SAFE/PHISHING trên artifact đã export. Toàn bộ xử lý HTML/DOM là tĩnh; không truy vấn DNS/WHOIS, không gọi URL, không thực thi JavaScript, không huấn luyện deep learning và không sửa nhãn hoặc source ViPhish.

## 2. Dataset và kiểm tra

- {bundle.validation['samples']} mẫu, PHISHING {bundle.validation['labels'].get('PHISHING', 0)}, SAFE {bundle.validation['labels'].get('SAFE', 0)}.
- Đường dẫn đã import: `{bundle.zip_path}`; ZIP khác hash trong Downloads không được sử dụng.
- ZIP CRC `{bundle.validation['zip_crc']}`, SHA-256 của {bundle.validation['artifact_payloads_hash_verified']} unique payload đã xác minh; {bundle.validation['reused_artifact_references']} tham chiếu dùng lại.
- DOM format: `{json.dumps(bundle.validation['dom_formats'], ensure_ascii=False)}`. Các biến DOM không được một format cung cấp được giữ missing; SimpleImputer được fit trong train fold.
- DOM_HTML xuất hiện ở {eda['dom_format_by_label'].get('HTML', {}).get('PHISHING', 0)} PHISHING và {eda['dom_format_by_label'].get('HTML', {}).get('SAFE', 0)} SAFE; model loại `dom_truncated` và không tạo missing-indicator để tránh học trực tiếp format.
- {feature_source['feature_count']} đặc trưng số trích từ URL/HTML/DOM/text; corpus visible text đi qua TF-IDF bên trong từng Pipeline.
- Không feature nào chứa ID, domain/hostname thô, capture path, label, review status, collection ID hoặc artifact provenance. Domain chỉ dùng cho grouping.
- Validation chi tiết: `reports/dataset_validation.md`.

## 3. EDA và chất lượng dữ liệu

- PHISHING/SAFE: {bundle.validation['labels'].get('PHISHING', 0)}/{bundle.validation['labels'].get('SAFE', 0)}; dữ liệu lệch lớp.
- Heuristic language indicators đánh dấu dấu tiếng Việt/lexicon; exporter không có nhãn ngôn ngữ đáng tin (ghi UNKNOWN), vì vậy đây không phải kết quả language detector.
- Domain label-purity sample-weighted: {eda['domain_group_label_purity_sample_weighted']:.3f}; {eda['samples_on_single_label_domain_groups']} mẫu thuộc domain group chỉ có một nhãn; {eda['cross_label_domain_groups']} group có cả hai nhãn. Đây là dấu hiệu cần lưu ý về source/domain confounding, không phải bằng chứng nguyên nhân.
- EDA p-value Mann-Whitney đã hiệu chỉnh BH, chỉ mô tả và không dùng chọn feature hay mô hình. Không diễn giải như hiệu năng dự đoán.
- Biểu đồ và bảng: `reports/eda_report.md`, `reports/figures/`, `reports/tables/`.

## 4. Duplicate detection và leakage grouping

- Exact/near duplicate pairs: {duplicates['pair_count']} (URL/artifact exact hash, near visible text, near HTML tag/attribute structure); ảnh screenshot không nối group.
- Domain/content leakage groups: {len(duplicates['groups'])}; largest group có {max(g['size'] for g in duplicates['groups'])} mẫu.
- Nhóm chứa cả hai nhãn: {len(duplicates['cross_label_collisions'])}.
- Domain group được tính offline bằng heuristic suffix; có thể gộp quá rộng hoặc không nhận ra một số multi-tenant host. Similarity threshold cố định: text {duplicates['text_similarity_threshold']}, HTML {duplicates['html_similarity_threshold']}.

## 5. Split và phương pháp

- Holdout: nhóm-aware {split['test_size_target']:.0%} mục tiêu, seed {split['seed']}; chọn candidate chỉ theo tỷ lệ kích thước và tỷ lệ nhãn, không xem kết quả model.
- Train {split['train_samples']} mẫu/{split['train_groups']} group; test {split['test_samples']} mẫu/{split['test_groups']} group; group overlap {split['group_overlap']}.
- Train folds: StratifiedGroupKFold dùng {split['cv']['used_folds']} folds; số independent groups/class: `{json.dumps(split['cv']['independent_groups_by_class'])}`.
- Pipeline fit imputation/scaling/TF-IDF riêng trong từng train fold.
- 35 cặp thí nghiệm: Dummy, Logistic Regression, Random Forest, Linear SVM, Gradient Boosting × URL_ONLY, HTML_ONLY, DOM_ONLY, TEXT_ONLY, URL_HTML, URL_HTML_DOM, ALL_FEATURES. Gradient Boosting dùng SVD 20 chiều cho nhánh sparse text và balanced sample weights.
- Chọn candidate cuối trong bốn nhóm không dùng DOM (`URL_ONLY`, `HTML_ONLY`, `TEXT_ONLY`, `URL_HTML`) theo grouped OOF Macro-F1; tie-break theo recall PHISHING rồi average precision. Nhóm có DOM vẫn được báo cáo nhưng chỉ xem là exploratory vì DOM_HTML format hoàn toàn trùng nhãn PHISHING. Holdout chỉ đánh giá candidate đã chọn một lần.

## 6. Kết quả grouped out-of-fold CV

| Feature group | Model | Macro-F1 | PHISHING recall | PR-AUC (AP) | PHISHING F1 |
|---|---|---:|---:|---:|---:|
{cv_table}

Bảng đầy đủ và độ lệch chuẩn giữa folds: `reports/tables/cv_model_comparison.csv`; metric từng fold: `reports/tables/cv_fold_metrics.csv`.

Candidate có Macro-F1 CV cao nhất nếu xét mọi nhóm là {best_overall_cv['feature_group']} / {best_overall_cv['model']} ({best_overall_cv['oof_macro_f1']:.3f}), nhưng có DOM nên chỉ báo cáo exploratory do format bias. Candidate đủ điều kiện cuối tốt nhất là {best_eligible_cv['feature_group']} / {best_eligible_cv['model']} ({best_eligible_cv['oof_macro_f1']:.3f}).

## 7. Holdout cuối của candidate đã chọn

- Candidate: **{metrics['feature_group']} / {metrics['model']}**.
- Accuracy {metrics['accuracy']:.3f}; Precision PHISHING {metrics['precision_phishing']:.3f}; Recall PHISHING {metrics['recall_phishing']:.3f}; F1 PHISHING {metrics['f1_phishing']:.3f}; Macro-F1 {metrics['macro_f1']:.3f}; ROC-AUC {metrics['roc_auc']:.3f}; PR-AUC/AP {metrics['pr_auc_average_precision']:.3f}.
- Confusion matrix (true rows SAFE, PHISHING; predicted columns SAFE, PHISHING): `[[TN={cm['tn']}, FP={cm['fp']}], [FN={cm['fn']}, TP={cm['tp']}]]`.
- PHISHING false negatives: {cm['fn']}; SAFE false positives: {cm['fp']}.
- Holdout predictions được lưu tại `models/final_test_predictions.csv`; metrics được tính lại khi chạy CLI `evaluate`.

### Lỗi trên holdout

| Sample ID | Nhãn thật | Dự đoán | Loại lỗi |
|---:|---|---|---|
{error_rows}

## 8. Feature importance

| Feature/component | Coefficient hoặc gain |
|---|---:|
{feature_table}

Với Logistic Regression, hệ số có dấu; với Random Forest/boosting là gain/importance không dấu. SVD component không ánh xạ một-một về feature nguồn. Importance mô tả hành vi mô hình và không chứng minh quan hệ nhân quả.

## 9. Hạn chế và hướng tiếp theo

- Chỉ có 311 mẫu và nhãn lệch; holdout theo group làm giảm số mẫu và kết quả có phương sai lớn.
- Mẫu thu thập có thể không đại diện prevalence thực tế; domain/source concentration có thể khiến heuristic URL/HTML học dấu hiệu nguồn thu thập.
- Domain suffix grouping là heuristic ngoại tuyến; cấu hình private suffix và tenant hosting có thể thay đổi. Near duplicate chỉ là kiểm tra similarity với ngưỡng đã nêu.
- EDA statistics không được dùng để chọn feature; test không tham gia lựa chọn. Dù vậy, việc chọn trong 35 ứng viên dựa CV có thể lạc quan; cần tập kiểm định độc lập lớn hơn, nhiều thời điểm/nguồn, và đánh giá calibration/threshold theo chi phí FN/FP.
- Đây là baseline nghiên cứu, không phải bằng chứng sẵn sàng vận hành.

## 10. Tái lập

```bash
.venv/bin/python -m src.cli all
.venv/bin/python -m pytest -q
```

Cấu hình và split IDs: `reports/experiments/experiment_config.json`, `reports/experiments/split.json`. Model và outputs nằm trong `models/`.
"""
    (report_dir / "ml_experiment_report.md").write_text(text, encoding="utf-8")


def _prepare_training(path):
    bundle = load_dataset(path)
    features, texts = _get_features(bundle)
    duplicates = _get_duplicates(bundle)
    y = np.asarray([sample["binary_label"] for sample in bundle.samples], dtype=int)
    group_ids = np.asarray([duplicates["group_for_sample"][sample["sample_id"]] for sample in bundle.samples])
    train_idx, test_idx, split = group_holdout_indices(y, group_ids)
    cv_splits, cv_summary = grouped_cv_splits(y[train_idx], group_ids[train_idx], max_splits=5)
    split["cv"] = cv_summary
    split["train_sample_ids"] = [int(features.index[i]) for i in train_idx]
    split["test_sample_ids"] = [int(features.index[i]) for i in test_idx]
    split["leakage_group_count"] = len(set(group_ids))
    split["duplicate_pair_count"] = duplicates["pair_count"]
    split["cross_label_group_collisions"] = duplicates["cross_label_collisions"]
    return bundle, features, texts, y, group_ids, train_idx, test_idx, cv_splits, split


def run_train(path):
    (bundle, features, texts, y, groups, train_idx, test_idx, cv_splits, split) = _prepare_training(path)
    comparison, cv_details = train_compare(features, texts, y, groups, train_idx, cv_splits)
    OUTPUTS["tables"].mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUTPUTS["tables"] / "cv_model_comparison.csv", index=False)
    cv_details["fold_metrics"].to_csv(OUTPUTS["tables"] / "cv_fold_metrics.csv", index=False)
    write_json(OUTPUTS["experiments"] / "split.json", split)
    write_json(OUTPUTS["experiments"] / "experiment_config.json", {
        "dataset_sha256": bundle.zip_sha256,
        "random_seed": 42, "label_mapping": {"SAFE": 0, "PHISHING": 1},
        "feature_groups": list(FEATURE_GROUPS),
        "models": ["DummyClassifier(prior)", "LogisticRegression(class_weight=balanced)",
                   "RandomForestClassifier(n_estimators=250,class_weight=balanced_subsample)",
                   "LinearSVC(class_weight=balanced,max_iter=10000,tol=1e-4,dual=auto)",
                   "GradientBoostingClassifier(n_estimators=100,class_weighted_sample_fit=True)"],
        "text_vectorization": {"word_ngram": [1, 2], "word_max_features": 12000,
                               "char_ngram": [3, 5], "char_max_features": 20000,
                               "fit_scope": "inside each training fold"},
        "group_split": split,
        "selection": "grouped OOF Macro-F1 among URL_ONLY, HTML_ONLY, TEXT_ONLY, URL_HTML; tie-break phishing recall then average precision",
        "exploratory_only_groups": ["DOM_ONLY", "URL_HTML_DOM", "ALL_FEATURES"],
        "selection_exclusion_reason": "DOM_HTML format occurs only in PHISHING samples, creating direct source-format confounding",
        "excluded_numeric_features": ["dom_truncated (missingness exactly marks DOM_HTML format)"],
        "imputer_add_indicator": False,
        "test_used_for_selection": False, "python": sys.version, "scikit_learn": sklearn.__version__,
    })
    final = fit_and_evaluate_best(comparison, features, texts, y, train_idx, test_idx, bundle.samples,
                                  OUTPUTS["models"])
    comparison.head(10).to_csv(OUTPUTS["tables"] / "cv_top_models.csv", index=False)
    write_json(OUTPUTS["experiments"] / "final_test_metrics.json", final["metrics"])
    write_json(OUTPUTS["experiments"] / "final_test_confusion_matrix.json", final["test_confusion_matrix"])
    config_path = OUTPUTS["experiments"] / "experiment_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["selected_model"] = final["selected_model"]
    config["final_test_metrics"] = final["metrics"]
    write_json(config_path, config)
    _write_ml_experiment_report(bundle)
    print("Grouped CV comparison (top 10):")
    print(comparison.head(10).to_string(index=False))
    print("\nOne-time grouped holdout evaluation of the CV-selected candidate:")
    print(json.dumps(final["metrics"], ensure_ascii=False, indent=2))


def run_evaluate(path):
    bundle = load_dataset(path)
    pred_path = OUTPUTS["models"] / "final_test_predictions.csv"
    metrics_path = OUTPUTS["experiments"] / "final_test_metrics.json"
    if not pred_path.exists() or not metrics_path.exists():
        raise FileNotFoundError("Run `python -m src.cli train` before evaluate")
    predictions = pd.read_csv(pred_path)
    expected_test = json.loads((OUTPUTS["experiments"] / "split.json").read_text(encoding="utf-8"))["test_sample_ids"]
    if set(predictions.sample_id.astype(int)) != set(expected_test):
        raise RuntimeError("Saved predictions do not cover the recorded holdout sample IDs")
    if not set(predictions.sample_id.astype(int)).issubset({s["sample_id"] for s in bundle.samples}):
        raise RuntimeError("Saved predictions refer to samples outside the validated dataset")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    label_map = {s["sample_id"]: s["binary_label"] for s in bundle.samples}
    y_true = [label_map[int(sid)] for sid in predictions.sample_id]
    y_pred = [1 if label == "PHISHING" else 0 for label in predictions.predicted_label]
    recomputed = calculate_metrics(y_true, y_pred, predictions.decision_score.to_numpy())
    for key, value in recomputed.items():
        if isinstance(value, float) and abs(value - float(metrics[key])) > 1e-12:
            raise RuntimeError(f"Saved metric mismatch for {key}: {metrics[key]} != {value}")
    print(json.dumps({"zip_sha256": bundle.zip_sha256, "test_samples": len(predictions),
                      "metrics_recomputed_from_saved_predictions": recomputed}, ensure_ascii=False, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description="ViPhish static ML research workflow")
    parser.add_argument("command", choices=("validate", "extract", "analyze", "train", "evaluate", "all"))
    parser.add_argument("--dataset", default=None, help="Verified dataset ZIP or extracted dataset directory")
    args = parser.parse_args(argv)
    path = dataset_path(args.dataset)
    commands = {"validate": run_validate, "extract": run_extract, "analyze": run_analyze,
                "train": run_train, "evaluate": run_evaluate}
    if args.command == "all":
        for command in ("validate", "extract", "analyze", "train", "evaluate"):
            print(f"\n=== {command.upper()} ===")
            commands[command](path)
    else:
        commands[args.command](path)


if __name__ == "__main__":
    main()
