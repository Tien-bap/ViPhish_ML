# Model artifacts

Thư mục này chứa các model artifacts đã được duyệt để chia sẻ nội bộ trên repository Private. Các đường dẫn dưới đây thuộc branch `develop`.

## Tải và xác minh

```bash
git lfs install
git clone --branch develop https://github.com/Tien-bap/ViPhish_ML.git
cd ViPhish_ML
git lfs pull
sha256sum -c artifacts/SHA256SUMS
```

Người dùng cần quyền đọc repository. Hai checkpoint PhoBERT được lấy qua Git LFS; file Git LFS pointer sẽ không thay thế được model weights nếu chưa tải LFS objects.

## Nội dung

```text
artifacts/
  baseline/url_html_logistic_regression/
    model.joblib
    metadata.json
  research/
    A_URL_XGBoost/model.joblib
    B_URL_HTML_XGBoost/model.joblib
    D_PhoBERT_First/{config.json,model.safetensors,metadata.json}
    D_PhoBERT_Multi/{config.json,model.safetensors,metadata.json}
  shared/phobert-tokenizer/       tokenizer, BPE codes, vocab và config
  licenses/PhoBERT-MIT-LICENSE.txt
  catalog.json                    catalog cả model đã và chưa phát hành
  manifest.json                   metadata và SHA-256
  SHA256SUMS
```

`joblib` pipelines có preprocessing đã fit. Baseline cần các 42 cột URL/HTML do `src.features.extract.extract_features` tạo. A cần 18 cột `url_*`; B cần 42 cột `url_*` và `html_*`. Model D cần visible text đã chuẩn hóa, phân đoạn VnCoreNLP và tokenizer assets. D file chỉ chứa PhoBERT text branch; để khớp metric trong catalog phải ghép với model B theo trọng số 0,5/0,5. Label mapping của mọi classifier là `0=SAFE`, `1=PHISHING`.

## Load model (không chạy prediction)

Dependencies baseline được ghim trong `requirements-lock.txt`; research trong `requirements-research-lock.txt`/`requirements-research.txt`. Python và các package version cụ thể được ghi trong từng `metadata.json`.

```python
import joblib

baseline = joblib.load(
    "artifacts/baseline/url_html_logistic_regression/model.joblib"
)
xgb_url = joblib.load("artifacts/research/A_URL_XGBoost/model.joblib")
xgb_url_html = joblib.load("artifacts/research/B_URL_HTML_XGBoost/model.joblib")
```

Load PhoBERT bằng Transformers và tokenizer đã phát hành:

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "artifacts/shared/phobert-tokenizer",
    use_fast=False,
    trust_remote_code=False,
    local_files_only=True,
)
phobert = AutoModelForSequenceClassification.from_pretrained(
    "artifacts/research/D_PhoBERT_Multi",
    local_files_only=True,
    trust_remote_code=False,
)
```

Các ví dụ chỉ xác nhận cách load artifact. Repository hiện chưa có CLI/API inference hoặc wrapper nhận URL/HTML/text thô.

## Dependency preprocessing ngoài repository

Training PhoBERT dùng VnCoreNLP RDRSegmenter 1.2 qua `py-vncorenlp`; môi trường chạy ghi nhận Java 21. VnCoreNLP được cài riêng để giữ dependency GPL-3.0-or-later tách khỏi gói này. Metadata ghi hash của các file đã dùng; downloader upstream hiện thời có thể trả về phiên bản khác. Hãy đối chiếu SHA-256 trong `manifest.json` trước khi dùng để tái lập. Ví dụ dùng thư mục output mà `.gitignore` loại khỏi Git:

```bash
mkdir -p models/research_models/vncorenlp
.venv/bin/python -c "import py_vncorenlp; py_vncorenlp.download_model(save_dir='models/research_models/vncorenlp')"
```

Tokenizer và PhoBERT weights xuất phát từ [`vinai/phobert-base`](https://huggingface.co/vinai/phobert-base) revision `01daacda68afe13d83023d16ec647239e344a1e6`. Tokenizer assets trong thư mục này kèm license MIT của PhoBERT. Pretrained base weights không được phát hành lại; model D đã fine-tune có weights riêng. VnCoreNLP có license GPL-3.0-or-later; hãy tuân thủ giấy phép khi tải và dùng dependency đó.

## Model chưa phát hành

- `C_TFIDF_LateFusion`: model thật đã train, nhưng vocabulary serialized có feature dạng số/contact-like; giữ ngoài repository đến khi data owner rà soát.
- `E_Stacking_A_to_D`: source joblib chứa ma trận xác suất OOF huấn luyện 243×4 và cần model C; không đóng gói thành model hoàn chỉnh.
- Initial `ALL_FEATURES` Logistic Regression: hai path nguồn có cùng SHA-256; dùng DOM HTML có confound trực tiếp với lớp PHISHING và vocabulary text có numeric/contact-like features. Chỉ giữ trong catalog ở trạng thái thăm dò.

Dataset ZIP, database, split IDs, reports, predictions theo sample, website HTML/DOM, PhoBERT base checkpoint và toàn bộ checkpoint VnCoreNLP không nằm trong thư mục phát hành.
