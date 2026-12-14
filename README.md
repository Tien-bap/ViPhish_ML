# ViPhish_ML

ViPhish_ML là dự án xử lý dữ liệu và nghiên cứu mô hình phân loại mẫu `SAFE`/`PHISHING` từ export ML của ViPhish. Repository chứa mã nguồn, cấu hình và test; không chứa dataset, database, checkpoint hay kết quả chạy trên dữ liệu nghiên cứu.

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

Kết quả chạy được ghi vào `data/`, `reports/` và `models/`; các thư mục này bị loại khỏi Git. `config/` và `notebooks/` trong thư mục nguồn ban đầu không có file cần thiết cho workflow hiện tại.

## 3. Thuật toán và mô hình có trong source

Workflow baseline trong `src.cli` so sánh 5 estimator: Dummy prior, Logistic Regression, Random Forest, Linear SVM và Gradient Boosting; trên 7 nhóm feature: URL, HTML, DOM, text và các tổ hợp được khai báo trong `src/features/extract.py`. Holdout và cross-validation tôn trọng leakage group. Chọn model cuối từ URL_ONLY, HTML_ONLY, TEXT_ONLY, URL_HTML; các nhóm có DOM chỉ mang tính thăm dò vì định dạng DOM có thể bị confound với nhãn trong dữ liệu hiện tại.

Workflow nghiên cứu tùy chọn trong `src.research_cli` có các nhánh:

- A: XGBoost trên đặc trưng URL.
- B: XGBoost trên URL và HTML.
- C: late fusion giữa B và TF-IDF/Logistic Regression trên visible text.
- D: PhoBERT fine-tune với một chunk đầu hoặc tối đa tám chunk, late fusion cùng B.
- E: Logistic Regression stacking từ dự đoán out-of-fold của A, B, C và D multi-chunk.

Tham số được đặt trong source và `configs/research_models.json`. Workflow research cần PhoBERT checkpoint, VnCoreNLP và các cache/split sinh từ workflow baseline; nó không phải bước nhẹ để chạy thử. Checkpoint và output của nghiên cứu không nằm trong repository.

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

Repository không kèm dataset. Lấy export được cấp quyền từ ViPhish_App, lưu bên ngoài Git (ví dụ `~/Downloads/`) và truyền đường dẫn tường minh cho các lệnh ở mục 7. CLI xác minh checksum trước khi xử lý.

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

Baseline lưu `models/selected_model.joblib`; research lưu các artifact riêng dưới `models/research_models/`. `evaluate` chỉ xác minh lại đánh giá holdout đã lưu. Source hiện chưa có CLI/API dự đoán cho URL hoặc trang mới, cũng chưa có tích hợp inference với ViPhish_App; việc nạp joblib và tạo interface sử dụng model cần được triển khai, kiểm thử riêng trước khi dùng.

## 9. Kiểm thử và khả năng tái lập

```bash
.venv/bin/python -m pytest -q
```

Để chạy toàn bộ test, bao gồm test estimator XGBoost, cài thêm dependencies research trước:

```bash
.venv/bin/python -m pip install -r requirements-research.txt
.venv/bin/python -m pytest -q
```

Test hiện có bao phủ loader bằng ZIP fixture nhỏ tạo trong test, kiểm tra hash/schema, feature và duplicate grouping, pipeline estimator, metric, một số nhánh XGBoost/TF-IDF/PhoBERT/stacking. Test không dùng dataset nghiên cứu, không chạy full CV trên 311 sample và không fine-tune PhoBERT. `configs/research_models.json` và random seed 42 mô tả một phần cấu hình; tái lập kết quả còn phụ thuộc đúng archive, cache/split, dependency lock, checkpoint PhoBERT và phiên bản model VnCoreNLP.

## 10. Giới hạn và phần chưa triển khai

- Dataset phải khớp checksum đã ghim; cập nhật dataset chưa được tự động hỗ trợ.
- Không có demo dataset trong repository; test dùng fixture tổng hợp nhỏ, không đại diện dữ liệu nghiên cứu.
- Chưa có API/CLI inference cho mẫu mới, dịch vụ triển khai, tích hợp App, calibration hoặc chọn ngưỡng theo chi phí vận hành.
- PhoBERT chạy CPU trong cấu hình research đã khai báo và cần checkpoint ngoài repository; huấn luyện research có thể tốn thời gian, RAM và dung lượng lưu trữ.
- Domain grouping dùng heuristic suffix offline; kết quả chỉ là nghiên cứu trên dữ liệu được cấp quyền, không phải bằng chứng sẵn sàng production.
- Không có license riêng được thêm vào bản này. Việc sử dụng dữ liệu và source cần tuân theo quyền truy cập, chính sách nghiên cứu và giấy phép của các thành phần upstream.

## Những gì không được commit

`.gitignore` loại dataset/export ZIP, database, cache/feature, reports và dự đoán, checkpoint/model, virtualenv, file môi trường và file tạm. Chỉ đưa dữ liệu vào thư mục làm việc cục bộ; không thêm credentials hoặc dữ liệu nghiên cứu vào commit.
