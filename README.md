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
- Huấn luyện PhoBERT chạy CPU theo cấu hình research đã khai báo, cần base checkpoint riêng và có thể tốn thời gian, RAM, dung lượng lưu trữ. Các fine-tuned checkpoint được duyệt để chia sẻ nằm trong Git LFS.
- Domain grouping dùng heuristic suffix offline; kết quả chỉ là nghiên cứu trên dữ liệu được cấp quyền, không phải bằng chứng sẵn sàng production.
- Không có license riêng được thêm vào bản này. Việc sử dụng dữ liệu và source cần tuân theo quyền truy cập, chính sách nghiên cứu và giấy phép của các thành phần upstream.

## Những gì không được commit

`.gitignore` loại dataset/export ZIP, database, cache/feature, reports và dự đoán, checkpoint/model, virtualenv, file môi trường và file tạm. Chỉ đưa dữ liệu vào thư mục làm việc cục bộ; không thêm credentials hoặc dữ liệu nghiên cứu vào commit.

## 11. Model artifacts đã huấn luyện

Các artifact đã kiểm kê nằm dưới `artifacts/` trên nhánh `develop`; dataset và output theo từng mẫu không được phát hành. Manifest và catalog ghi SHA-256, kích thước, label mapping, cấu hình, dependencies, feature schema và trạng thái phát hành: [`artifacts/manifest.json`](artifacts/manifest.json), [`artifacts/catalog.json`](artifacts/catalog.json). Tải và load chi tiết xem [`artifacts/README.md`](artifacts/README.md).

Source có 7 loại estimator tính cả Dummy prior làm baseline tham chiếu: Logistic Regression, Random Forest, Linear SVM, Gradient Boosting, XGBoost, PhoBERT fine-tuning và Dummy. Baseline đã so sánh các estimator bằng grouped CV; chỉ model được chọn và các artifact research đã lưu được tính là model artifacts bên dưới. Hai file initial run có cùng SHA-256 nên chỉ tính là một model duy nhất.

Dataset huấn luyện là export có SHA-256 `d313bcd3fbad6934486da04ab1e54987b38e0a7a772baa29337cff166faba32f`, gồm 311 mẫu (200 SAFE, 111 PHISHING). Baseline dùng seed 42, 243 mẫu train, holdout nhóm 68 mẫu và 5 grouped folds. Research A–E dùng cùng dataset/split, seed 42, hai grouped outer folds cho A–D; E chỉ có kết quả holdout. Tất cả kết quả trong bảng là holdout 68 mẫu đã được dùng lại trong các lần phân tích, không phải đánh giá độc lập mới.

| Model đã lưu | Thuật toán và đầu vào | Kích thước gốc | Accuracy | Macro-F1 | Recall PHISHING | AP (average precision) | Trạng thái |
|---|---|---:|---:|---:|---:|---:|---|
| Baseline URL+HTML | Logistic Regression; 42 đặc trưng URL/HTML | 3.505 B | 0,882 | 0,875 | 0,917 | 0,926 | Phát hành |
| A_URL_XGBoost | XGBoost; URL (18 đặc trưng) | 17.147 B | 0,838 | 0,827 | 0,833 | 0,918 | Phát hành |
| B_URL_HTML_XGBoost | XGBoost; URL+HTML (42 đặc trưng) | 17.710 B | 0,897 | 0,890 | 0,917 | 0,936 | Phát hành |
| D PhoBERT First + B | PhoBERT; visible text, late fusion URL+HTML | 540.024.217 B | 0,706 | 0,622 | 0,333 | 0,789 | Phát hành qua Git LFS |
| D PhoBERT Multi + B | PhoBERT; tối đa 8 text chunks, late fusion URL+HTML | 540.024.217 B | 0,765 | 0,698 | 0,417 | 0,892 | Phát hành qua Git LFS |
| C TF-IDF Late Fusion | XGBoost + TF-IDF/Logistic Regression; URL+HTML+text | 373.910 B | 0,897 | 0,886 | 0,833 | 0,920 | Chưa phát hành: vocabulary có chuỗi số dạng liên hệ cần data-owner rà soát |
| E Stacking A–D | Logistic Regression trên xác suất base models | 5.313 B | 0,882 | 0,875 | 0,917 | 0,969 | Chưa phát hành: phụ thuộc C và file gốc còn kèm ma trận OOF train 243×4 |
| Initial ALL_FEATURES | Logistic Regression; URL+HTML+DOM+text | 518.846 B | 0,941 | 0,936 | 0,917 | 0,973 | Không phát hành: DOM HTML confound hoàn toàn với PHISHING; hai bản lưu giống hệt nhau |

Model PhoBERT công bố ở đây là text branch đã fine-tune; các metric D trong bảng là hệ late fusion cùng model B với trọng số 0,5/0,5. Baseline initial ALL_FEATURES chỉ là kết quả thăm dò do tín hiệu DOM bị confound, không nên so sánh như kết quả độc lập. C được giữ lại cục bộ vì vocabulary TF-IDF có các feature dạng số dài/contact-like; không có chuỗi cụ thể nào được đưa vào catalog.

Hai file `model.safetensors` của D lớn hơn giới hạn file Git thông thường nên dùng Git LFS; mỗi file khoảng 540 MB. PhoBERT tokenizer assets cần cho preprocessing được lưu ở `artifacts/shared/phobert-tokenizer/` kèm license MIT của upstream. Pretrained base weights không được copy. VnCoreNLP RDRSegmenter không được đóng gói; đây là dependency GPL-3.0-or-later, có hướng dẫn cài từ upstream trong metadata và README artifacts.

Model artifacts đã được load bằng dependencies trong lockfiles; PhoBERT tokenizer, hai model safetensors, XGBoost và baseline pipeline đều load được. Không chạy lại training, không fine-tune PhoBERT và không gọi prediction trên website mới. **CLI/API inference chưa được triển khai.** Các file weights có thể lưu dấu thống kê từ corpus huấn luyện; việc giữ repository Private và không phát hành raw dataset/sample-level output là một phần của phạm vi này.
