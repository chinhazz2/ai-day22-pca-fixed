# AI Day 22–23: PCA và Feature Selection

Thực nghiệm phân loại chữ số trên `sklearn.datasets.load_digits` (64 đặc trưng), so sánh Logistic Regression, PCA và SelectKBest. Chọn mô hình theo F1-macro cross-validation trên tập train, sau đó đánh giá trên tập test.

## Cài đặt trên Windows (PowerShell)

Mở terminal tại thư mục chứa `train.py`. Nếu `.venv` cũ bị lỗi, đổi tên hoặc xóa nó trước khi tạo lại. Không sao chép môi trường ảo từ máy khác.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Nếu không có Python 3.10, dùng `py -m venv .venv` với bản Python tương thích. Có thể kích hoạt bằng `.\.venv\Scripts\Activate.ps1`, nhưng không bắt buộc. Các lệnh dưới đây dùng trực tiếp Python của venv nên không cần thay đổi Execution Policy.

## Chạy chương trình

```powershell
.\.venv\Scripts\python.exe day22_pca.py
.\.venv\Scripts\python.exe day23_feature_selection.py
.\.venv\Scripts\python.exe train.py
```

Dùng `day22_pca.py --show` nếu muốn mở cửa sổ biểu đồ.

| File | Chức năng |
| --- | --- |
| `day22_pca.py` | So sánh số thành phần PCA, lưu CSV và biểu đồ |
| `day23_feature_selection.py` | So sánh Baseline, PCA và SelectKBest |
| `ml_project/models.py` | Khai báo pipeline dùng chung |
| `train.py` | Chọn, huấn luyện, đánh giá và lưu pipeline |
| `requirements.txt` | Danh sách thư viện |

Đầu ra được tạo trong thư mục project, bất kể terminal đang ở thư mục nào:

- `output/pca_cv_results.csv`, `output/pca_cv_plot.png`
- `output/cv_results.csv`, `output/test_summary.csv`
- `artifacts/digits_pipeline.joblib`, `artifacts/metrics.json`

Bản ZIP mã nguồn không chứa `.git`, `.venv` hoặc kết quả sinh tự động. Nếu đã có repository Git, chép các file mã nguồn mới vào repository cũ để giữ lịch sử commit và remote. Không xóa `.git`.

Đã kiểm thử trên Python 3.13.5, scikit-learn 1.8.0. Kết quả có thể thay đổi nhẹ theo phiên bản thư viện. Môi trường Windows/Python 3.10 chưa được kiểm thử trực tiếp.
