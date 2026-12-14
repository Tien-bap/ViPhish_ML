# ViPhish_ML

ViPhish_ML là dự án xử lý dữ liệu và nghiên cứu mô hình phân loại mẫu `SAFE`/`PHISHING` từ export ML của ViPhish. Repository chứa mã nguồn, cấu hình, test và một số model artifact đã được rà soát để chia sẻ nội bộ. Repository không chứa dataset, database, HTML/DOM theo mẫu hoặc dự đoán theo từng mẫu.

## 1. Quan hệ với ViPhish_App

`ViPhish_App` thu thập artifact, quản lý quá trình gán nhãn và xuất ML Dataset. ViPhish_ML nhận file export đó để xác thực, trích đặc trưng, chia tập theo nhóm, huấn luyện và đánh giá mô hình. Chức năng **Export ML Dataset** trong App chỉ tạo đầu vào cho pipeline; nó không phải mã nguồn huấn luyện.

Loader hiện chỉ chấp nhận archive có SHA-256 đã ghim trong `src/dataset/loader.py`:

```text
d313bcd3fbad6934486da04ab1e54987b38e0a7a772baa29337cff166faba32f
```

Archive này không được lưu trong repository. Export khác checksum sẽ bị từ chối; muốn dùng một phiên bản dataset khác cần rà soát và cập nhật chính sách checksum cùng dữ liệu/split phụ thuộc, thay vì bỏ qua bước xác thực.

Pipeline đọc HTML/DOM như dữ liệu tĩnh: không gọi URL, DNS hay WHOIS và không thực thi JavaScript. Nhãn được ánh xạ `SAFE=0`, `PHISHING=1`.

## 2. Cấu trúc mã nguồn

```text
src/
  analysis/       EDA và thống kê mô tả
  dataset/        đọc, kiểm tra archive và nhóm duplicate/leakage
  evaluation/     metric baseline và research
  features/       trích đặc trưng URL, HTML, DOM, visible text
  models/         baseline, XGBoost, TF-IDF, PhoBERT và stacking
  training/       pipeline baseline, chia nhóm và workflow research
  cli.py          validate / extract / analyze / train / evaluate / all
  research_cli.py chạy các thí nghiệm mở rộng A–E
configs/
  research_models.json  tham số đã khai báo cho thí nghiệm A–E
tests/                  test loader, feature, pipeline, metric và model research
requirements*.txt       dependencies theo nhóm và snapshot môi trường
```

Kết quả chạy cục bộ được ghi vào `data/`, `reports/` và `models/`; các thư mục này bị loại khỏi Git. Các model được chọn để phát hành được sao chép đã kiểm tra vào `artifacts/`. `config/` và `notebooks/` trong thư mục nguồn ban đầu không có file cần thiết cho workflow hiện tại.

## 3. Thuật toán và mô hình có trong source

Workflow baseline trong `src.cli` so sánh 5 estimator: Dummy prior, Logistic Regression, Random Forest, Linear SVM và Gradient Boosting; trên 7 nhóm feature: URL, HTML, DOM, text và các tổ hợp được khai báo trong `src/features/extract.py`. Holdout và cross-validation tôn trọng leakage group. Chọn model cuối từ URL_ONLY, HTML_ONLY, TEXT_ONLY, URL_HTML; các nhóm có DOM chỉ mang tính thăm dò vì định dạng DOM có thể bị confound với nhãn trong dữ liệu hiện tại.

Workflow nghiên cứu trong `src.research_cli` có các nhánh:

- A: XGBoost trên đặc trưng URL.
- B: XGBoost trên URL và HTML.
- C: late fusion giữa B và TF-IDF/Logistic Regression trên visible text.
- D: PhoBERT fine-tune với một chunk đầu hoặc tối đa tám chunk, late fusion cùng B.
- E: Logistic Regression stacking từ dự đoán out-of-fold của A, B, C và D multi-chunk.

Tham số được đặt trong source và `configs/research_models.json`. Chạy lại workflow research cần PhoBERT checkpoint, VnCoreNLP và các cache/split sinh từ workflow baseline; đây không phải bước nhẹ để chạy thử. Các checkpoint sinh ra cục bộ không tự động được thêm vào Git. Một số artifact đã chọn và đánh giá tổng hợp được lưu riêng trong `artifacts/`.

## 4. Môi trường và dependencies

Môi trường được ghi nhận cho source này là Ubuntu/Linux với Python 3.14.4. `requirements.txt` chứa các khoảng phiên bản cho baseline; `requirements-lock.txt` là snapshot đã dùng cho baseline. Các file `requirements-research*.txt` bổ sung XGBoost, Transformers, SentencePiece và py-vncorenlp. PyTorch CPU được cài riêng theo lệnh dưới đây.

Dependencies chính: NumPy, pandas, SciPy, scikit-learn, BeautifulSoup, Matplotlib, seaborn, joblib, pytest; workflow research thêm XGBoost, Transformers, SentencePiece, py-vncorenlp và PyTorch.

## 5. Cài đặt và chạy trên Ubuntu

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git
git clone https://github.com/Tien-bap/ViPhish_ML.git
cd ViPhish_ML
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

Để dùng đúng các phiên bản trong snapshot baseline, cài `requirements-lock.txt` thay cho `requirements.txt`:

```bash
.venv/bin/python -m pip install -r requirements-lock.txt
```

Repository không kèm Frozen Dataset ZIP hoặc raw page content. Feature dataset số đã rà soát nằm dưới `datasets/`; để trích xuất lại từ nguồn, cần export ZIP được cấp quyền, lưu bên ngoài Git (ví dụ `~/Downloads/`) và truyền đường dẫn cho các lệnh ở mục 7. CLI xác minh checksum trước khi xử lý.

## 6. Windows qua WSL2 hoặc máy ảo Ubuntu

Cài WSL2 với một bản Ubuntu hoặc tạo máy ảo Ubuntu, mở terminal Linux, rồi làm theo mục 5. Nên clone repository và lưu dataset trong filesystem Linux (ví dụ `~/projects/`), không đặt môi trường Python trong thư mục Windows mount. Các lệnh Python và CLI bên dưới giống Ubuntu; không có workflow Windows native riêng trong source.

## 7. Chuẩn bị dataset và chạy pipeline

Export ML Dataset từ ViPhish_App cần giữ nguyên archive ZIP. Không giải nén, đổi tên nội dung hoặc sửa manifest/artifact. Đường dẫn trong ví dụ là placeholder cho file được cấp quyền:

```bash
DATASET="$HOME/Downloads/ViPhish_ML_Dataset.zip"
.venv/bin/python -m src.cli validate --dataset "$DATASET"
```

Sau khi xác thực thành công, các bước baseline có thể chạy riêng:

```bash
.venv/bin/python -m src.cli extract --dataset "$DATASET"
.venv/bin/python -m src.cli analyze --dataset "$DATASET"
.venv/bin/python -m src.cli train --dataset "$DATASET"
.venv/bin/python -m src.cli evaluate --dataset "$DATASET"
```

Hoặc chạy toàn bộ theo thứ tự validate, extract, analyze, train, evaluate:

```bash
.venv/bin/python -m src.cli all --dataset "$DATASET"
```

`extract` tạo cache đặc trưng và leakage group; `train` tạo split theo group, so sánh estimator bằng grouped CV, fit candidate được chọn và đánh giá holdout; `evaluate` kiểm tra lại metric từ dự đoán holdout đã lưu. Lệnh training không phải demo nhỏ: khối lượng phụ thuộc dataset và số mô hình/fold.

## 8. Thí nghiệm research và sử dụng model

Workflow A–E cần chạy baseline trước để tạo feature cache, leakage group và `reports/experiments/split.json`. Cài dependencies research:

```bash
.venv/bin/python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-research.txt
```

PhoBERT cần checkpoint tại `models/research_models/checkpoints/phobert-base`. Revision được ghim trong `src/models/phobert.py` và `configs/research_models.json`; lệnh sau tải checkpoint riêng vào máy, không đưa vào Git:

```bash
.venv/bin/hf download vinai/phobert-base --revision 01daacda68afe13d83023d16ec647239e344a1e6 --local-dir models/research_models/checkpoints/phobert-base
```

VnCoreNLP cần Java runtime tương thích và thư mục model tại `models/research_models/vncorenlp`. Tạo thư mục rồi dùng downloader có trong dependency `py-vncorenlp`:

```bash
mkdir -p models/research_models/vncorenlp
.venv/bin/python -c "import py_vncorenlp; py_vncorenlp.download_model(save_dir='models/research_models/vncorenlp')"
```

Downloader py-vncorenlp lấy model từ nhánh upstream hiện thời; source hiện không ghim revision của VnCoreNLP. Sau khi baseline và các model phụ trợ đã sẵn sàng, chạy:

```bash
.venv/bin/python -m src.research_cli run --dataset "$DATASET"
```

Lệnh `src.cli train` vẫn lưu model tốt nhất chung vào `models/selected_model.joblib` và giữ nguyên 35 tổ hợp CV. Năm artifact được phát hành nằm độc lập dưới `artifacts/baseline/`; có thể tái huấn luyện các lựa chọn đã chốt bằng `src.retrain_baselines` theo mục 11. Research lưu artifact riêng dưới `models/research_models/`. `evaluate` kiểm tra metric holdout đã lưu. Chưa có CLI/API dự đoán cho URL hoặc trang mới, hay tích hợp inference với ViPhish_App.

## 9. Kiểm thử và khả năng tái lập

```bash
.venv/bin/python -m pytest -q
```

Để chạy toàn bộ test, bao gồm test estimator XGBoost, cài thêm dependencies research trước:

```bash
.venv/bin/python -m pip install -r requirements-research.txt
.venv/bin/python -m pytest -q
```

Test hiện có bao phủ loader bằng ZIP fixture, feature và duplicate grouping, pipeline estimator, metric, các nhánh research, checksum/schema của feature release, load model và tái huấn luyện Dummy trong thư mục tạm. Test không chạy full CV trên 311 mẫu và không fine-tune PhoBERT. `configs/research_models.json`, `configs/baseline_release.json` và random seed 42 ghi cấu hình; chạy lại workflow A–E còn cần PhoBERT checkpoint và phiên bản VnCoreNLP phù hợp.

## 10. Giới hạn và phạm vi dữ liệu

- Repository có feature dataset số đã rà soát, không có Frozen Dataset ZIP hoặc raw HTML, DOM, screenshot, hay visible text.
- `visible_text` có chuỗi giống URL, email và số điện thoại nên bị loại. `dom_truncated` bị loại vì việc thiếu giá trị đánh dấu định dạng nguồn có tương quan trực tiếp với nhãn.
- Vì raw text không được phát hành, feature dataset không tái tạo được nhánh TF-IDF của nhóm TEXT_ONLY. DOM-containing groups chỉ là exploratory do source-format confounding.
- Holdout gồm 68 mẫu theo leakage group. Các metric holdout bên dưới được báo cáo một lần cho các model đã chọn bằng CV; holdout này cũng từng được dùng trong các workflow nghiên cứu trước, nên không phải đánh giá độc lập.
- Grouping domain là heuristic suffix offline. Kết quả chỉ mô tả tập nghiên cứu này, không phải bằng chứng sẵn sàng production.
- Chưa có CLI/API inference cho mẫu mới, dịch vụ triển khai, tích hợp ViPhish_App, calibration hay chọn ngưỡng theo chi phí vận hành.
- PhoBERT fine-tuning cần checkpoint base riêng cùng VnCoreNLP; hướng dẫn và giấy phép upstream được ghi trong artifact README.

`.gitignore` tiếp tục loại raw dataset, database, local caches, reports, checkpoints, credentials và môi trường Python. Chỉ feature dataset đã rà soát trong `datasets/` và artifact đã duyệt trong `artifacts/` được theo dõi.

## 11. Năm baseline model đã phát hành

Các baseline độc lập, metadata và manifest nằm dưới `artifacts/baseline/`. Repository giữ nguyên bảng tổng hợp cả 35 tổ hợp tại [`artifacts/baseline/cv_model_comparison.csv`](artifacts/baseline/cv_model_comparison.csv). Catalog toàn bộ artifact, kể cả các model research chưa phát hành, ở [`artifacts/catalog.json`](artifacts/catalog.json); checksum và provenance ở [`artifacts/manifest.json`](artifacts/manifest.json) và [`artifacts/SHA256SUMS`](artifacts/SHA256SUMS).

| Model | Thuật toán | Feature group | Số đặc trưng | Bytes | Accuracy | Precision | Recall | F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Dummy | Prior baseline | URL_ONLY | 18 | 2,376 | 0.6471 | 0.0000 | 0.0000 | 0.0000 |
| Logistic Regression | Balanced, C=1, max_iter=2,500 | URL_HTML | 42 | 3,505 | 0.8824 | 0.7857 | 0.9167 | 0.8462 |
| Random Forest | 250 trees, balanced_subsample | URL_ONLY | 18 | 401,232 | 0.8382 | 0.7407 | 0.8333 | 0.7843 |
| Linear SVM | LinearSVC, balanced, C=1 | URL_HTML | 42 | 3,430 | 0.8676 | 0.7778 | 0.8750 | 0.8235 |
| Gradient Boosting | 100 stages, balanced train weights | URL_ONLY | 18 | 24,658 | 0.8529 | 0.7917 | 0.7917 | 0.7917 |

Precision, recall and F1 use PHISHING as the positive class. All five models were selected independently using pooled grouped out-of-fold Macro-F1 on the training partition, with phishing recall and average precision as tie-breaks. `Dummy` has equal CV scores for all groups; URL_ONLY is the canonical reference. DOM_ONLY, URL_HTML_DOM and ALL_FEATURES remain in the 35-row comparison as exploratory groups. Selection did not use the holdout.

The seven tested feature groups are URL_ONLY, HTML_ONLY, DOM_ONLY, TEXT_ONLY, URL_HTML, URL_HTML_DOM and ALL_FEATURES. The experiment crossed these groups with Dummy, Logistic Regression, Random Forest, Linear SVM and Gradient Boosting. TF-IDF vectorizers, imputation and scaling are fitted inside each training fold. Final models and their preprocessing pipelines were fitted on the 243 training samples only. Label mapping is `SAFE=0`, `PHISHING=1`.

The full model SHA-256 values, selected feature columns, CV metrics, fixed holdout metrics, parameters, split version and dependency versions are in each model's `metadata.json`. For example, the Random Forest metadata is [`artifacts/baseline/url_only_random_forest/metadata.json`](artifacts/baseline/url_only_random_forest/metadata.json).

### Feature dataset

[`datasets/features/numeric_v2.csv`](datasets/features/numeric_v2.csv) has 311 rows (200 SAFE, 111 PHISHING), 67 ordered numeric feature columns, sample IDs and labels. It also stores the fixed `train`/`holdout` split and opaque leakage-group tokens so a rebuild can keep groups together. Its size is 73,363 bytes; SHA-256 is `104e8dab83485d6ff7f3695e840f86e3b037c8e1e485cd236981da6d8ff5cf8b`. Read it with pandas `float_precision="round_trip"` to preserve the extracted float values exactly. Full schema and provenance are in [`datasets/metadata/numeric_v2.json`](datasets/metadata/numeric_v2.json).

URL, HTML, DOM and scalar text features use column prefixes. The 18 URL and 24 HTML columns make the 42-feature URL_HTML group; the three selected URL_ONLY models use the 18 URL features. The released feature table is for this private research repository and is not a sample of raw website content.

Read the dataset and load the five pipelines without running predictions:

```python
import joblib
import pandas as pd

data = pd.read_csv("datasets/features/numeric_v2.csv", float_precision="round_trip")
models = {
    "dummy": joblib.load("artifacts/baseline/dummy_url_only/model.joblib"),
    "logistic_regression": joblib.load(
        "artifacts/baseline/url_html_logistic_regression/model.joblib"
    ),
    "random_forest": joblib.load("artifacts/baseline/url_only_random_forest/model.joblib"),
    "linear_svm": joblib.load("artifacts/baseline/url_html_linear_svm/model.joblib"),
    "gradient_boosting": joblib.load(
        "artifacts/baseline/url_only_gradient_boosting/model.joblib"
    ),
}
url_html_columns = [c for c in data if c.startswith(("url_", "html_"))]
assert len(url_html_columns) == 42
```

### Retrain the five selected baselines

Install the pinned baseline dependencies, then train the five fixed CV-selected pipelines from the released feature dataset:

```bash
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m src.retrain_baselines --output models/retrained_baseline
```

The command and Python loading/reading examples above were run against this release. The training command does not rerun 35 CV experiments or use holdout rows for fitting/selection. It writes separate joblib and metadata files under the ignored `models/retrained_baseline/` directory. Add `--evaluate-holdout` only to calculate the fixed holdout metrics; do not use them to tune or select a model.

### Research model artifacts

The separate A–E workflow remains unchanged. The published research bundles and withheld artifacts are catalogued below; PhoBERT's reported numbers are late-fusion results with model B (weight 0.5/0.5), not the text branch alone.

| Model | Thuật toán và đầu vào | Kích thước gốc | Accuracy | Macro-F1 | Recall PHISHING | AP | Trạng thái |
|---|---|---:|---:|---:|---:|---:|---|
| A_URL_XGBoost | XGBoost; URL (18 đặc trưng) | 17,147 B | 0.838 | 0.827 | 0.833 | 0.918 | Published |
| B_URL_HTML_XGBoost | XGBoost; URL+HTML (42 đặc trưng) | 17,710 B | 0.897 | 0.890 | 0.917 | 0.936 | Published |
| D PhoBERT First + B | PhoBERT; text, late fusion URL+HTML | 540,024,217 B | 0.706 | 0.622 | 0.333 | 0.789 | Published through Git LFS |
| D PhoBERT Multi + B | PhoBERT; up to 8 text chunks, late fusion URL+HTML | 540,024,217 B | 0.765 | 0.698 | 0.417 | 0.892 | Published through Git LFS |
| C TF-IDF Late Fusion | XGBoost + TF-IDF/Logistic Regression | 373,910 B | 0.897 | 0.886 | 0.833 | 0.920 | Withheld: vocabulary needs data-owner review |
| E Stacking A–D | Logistic Regression over base-model probabilities | 5,313 B | 0.882 | 0.875 | 0.917 | 0.969 | Withheld: includes OOF training data and depends on C |
| Initial ALL_FEATURES | Logistic Regression; URL+HTML+DOM+text | 518,846 B | 0.941 | 0.936 | 0.917 | 0.973 | Exploratory only: DOM format is confounded with PHISHING |

The PhoBERT `model.safetensors` files use Git LFS. PhoBERT tokenizer assets are included with the upstream MIT license; pretrained base weights are not included. VnCoreNLP is an external GPL-3.0-or-later dependency and is not bundled. The dataset archive, raw page content and per-sample prediction/error reports are excluded.

No CLI/API inference for the new website or ViPhish_App integration is included.
