# Dự đoán sinh viên bỏ học bằng MLP và Random Forest

**Bài tập lớn môn Học máy (CO3117), HCMUT**

Nhóm em dùng thông tin lúc nhập học và kết quả năm nhất của sinh viên để dự đoán sinh viên đó sẽ:

| Nhãn | Ý nghĩa |
|---|---|
| **Dropout** | Bỏ học |
| **Enrolled** | Vẫn đang học, chưa tốt nghiệp đúng hạn |
| **Graduate** | Tốt nghiệp |

Nhóm so sánh hai mô hình: **MLP** (mạng nơ-ron) và **Random Forest**. Báo cáo đầy đủ ở [BKU/report.pdf](BKU/report.pdf).

## Kết quả chính (tập test, 664 sinh viên)

| Mô hình | Accuracy | **Macro-F1** | ROC-AUC |
|---|---|---|---|
| Baseline (luôn đoán "Graduate") | 0.499 | 0.222 | 0.500 |
| MLP (AdamW) | 0.774 | 0.741 | 0.905 |
| MLP (SGD + Momentum) | 0.764 | 0.730 | 0.900 |
| **Random Forest** | **0.803** | **0.749** | **0.910** |

![So sánh mô hình](model_comparison_multiclass.png)

Random Forest nhỉnh hơn MLP một chút, và cả hai mô hình đều vượt xa baseline. Lớp **Enrolled** khó nhất (F1 khoảng 0.55) với cả hai mô hình.

---

## 1. Dataset

**Nguồn:** [Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) trên UCI Machine Learning Repository (Realinho và cộng sự, 2021). Giấy phép CC BY 4.0.

- 4424 sinh viên, 34 đặc trưng, 1 cột nhãn `Target`.
- Dữ liệu sạch: không có giá trị thiếu, không có dòng trùng.
- Gồm 9 đặc trưng phân loại (ngành học, nghề nghiệp của bố mẹ, ...), 8 đặc trưng nhị phân (nợ học phí, học bổng, ...) và 17 đặc trưng số (tuổi, số môn qua, điểm học kỳ 1 và 2, ...).

**Vì sao phù hợp với ML:**
- Có nhãn sẵn, nên đây là bài toán học có giám sát (supervised learning) chuẩn.
- Số mẫu đủ để train và đánh giá.
- Đặc trưng đa dạng.
- Việc bỏ học phụ thuộc vào nhiều yếu tố kết hợp với nhau (học lực, tài chính, tuổi, ...), khó viết thành luật bằng tay, nên để mô hình tự học từ dữ liệu là hợp lý.

**Thách thức chính:**

| Thách thức | Con số | Cách nhóm xử lý |
|---|---|---|
| Mất cân bằng lớp | Graduate 50%, Dropout 32%, Enrolled 18% | Đặt trọng số lớp trong mô hình, dùng macro-F1 làm metric chính |
| Lớp Enrolled mơ hồ | Sinh viên chưa có kết quả cuối cùng | Phân tích riêng trong báo cáo |
| Đặc trưng phân loại có nhiều mã hiếm | One-hot đầy đủ ra 220 cột, trong đó 149 mã chiếm < 1% | Gộp các mã hiếm, còn 106 cột |
| Phân phối lệch | 5 cột có \|skew\| > 2 | Biến đổi `log1p` |
| Dữ liệu nhỏ, dễ overfit | 3096 mẫu train | Dropout, weight decay, early stopping |

## 2. Cài đặt và chạy

**Môi trường:** Python 3.10 trở lên, chạy được trên CPU, không cần GPU.

```bash
# 1. (Khuyến khích) tạo môi trường ảo
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2. Cài thư viện (phiên bản cố định trong requirements.txt)
pip install -r requirements.txt

# 3. Chạy theo đúng thứ tự
python data_summary.py     # khám phá dữ liệu       (~5 giây)
python mlp.py              # train MLP              (~10 giây)
python randomForest.py     # train Random Forest    (~1 phút)
python compare_models.py   # so sánh (cần 2 bước trên chạy trước)
```

> Trên Windows, nếu terminal báo lỗi khi in tiếng Việt, chạy `$env:PYTHONIOENCODING="utf-8"` (PowerShell) trước.

Seed cố định (`SEED = 42`), nên chạy lại sẽ cho đúng các con số ở trên.

## 3. Các file trong thư mục

```
dataset.csv ──┬──> data_summary.py ──> eda/*.png                      (khám phá dữ liệu)
              ├──> mlp.py ───────────> results_mlp_multiclass.json
              │                        optimizer_comparison_multiclass.png
              └──> randomForest.py ──> results_rf_multiclass.json
                                       rf_feature_importance_multiclass.png
                   results_*.json ───> compare_models.py ──> model_comparison_multiclass.png

BKU/       báo cáo LaTeX (report.tex -> report.pdf)
requirements.txt   danh sách thư viện
```

## 4. Phương pháp (tóm tắt)

|  | MLP | Random Forest |
|---|---|---|
| Tiền xử lý | One-hot, gộp mã hiếm, `log1p`, StandardScaler | Không cần, dùng dữ liệu gốc |
| Cấu hình | 106 → 64 → 32 → 3, BatchNorm, ReLU, Dropout 0.3 | 600 cây, `max_depth=20`, `min_samples_leaf=2`, `max_features=0.3` |
| Mất cân bằng lớp | `CrossEntropyLoss` có trọng số lớp | `class_weight="balanced_subsample"` |
| Chọn mô hình | Early stopping theo val loss | Grid search 36 tổ hợp theo val macro-F1 |

Cả hai mô hình dùng **cùng một cách chia dữ liệu** train/val/test = 70/15/15, chia theo tỉ lệ lớp (stratified).

## 5. Vì sao chọn các metric này

| Metric | Nhóm dùng để làm gì |
|---|---|
| **Macro-F1** (chính) | Tính F1 cho từng lớp rồi lấy trung bình cộng, nên lớp nhỏ (Enrolled) được tính ngang lớp lớn. Đây là thước đo công bằng nhất khi dữ liệu mất cân bằng |
| Precision / Recall từng lớp | Recall Dropout cho biết **bắt được bao nhiêu sinh viên thật sự bỏ học**. Đây là điều nhà trường quan tâm nhất |
| ROC-AUC | Đo khả năng xếp hạng xác suất, không phụ thuộc ngưỡng quyết định |
| Confusion matrix | Cho thấy mô hình nhầm lớp nào với lớp nào |
| Accuracy | Chỉ để tham khảo. Baseline luôn đoán "Graduate" đã đạt 50% accuracy dù không học gì, nhưng macro-F1 của nó chỉ 0.22 |

## 6. Ghi chú

- Biến `TASK` ở đầu các file chọn cách đặt bài toán: `"multiclass"` (mặc định), `"binary"` hoặc `"binary_no_enroll"`. Cả 4 file phải dùng cùng một giá trị.
- Mô hình dùng điểm học kỳ 1 và 2, nên đây là dự đoán **sau năm nhất**, không phải ngay lúc nhập học.
- Biên dịch báo cáo: `cd BKU` rồi `latexmk -pdf report.tex` (cần TeX Live hoặc MiKTeX).
