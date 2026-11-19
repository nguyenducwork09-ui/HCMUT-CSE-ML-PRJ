"""
Random Forest dự đoán kết quả học tập của sinh viên (Dropout / Enrolled / Graduate).
Mô hình đối chứng cho MLP: dùng CÙNG cách chia train/val/test (seed 42, stratified
70/15/15) như mlp.py để so sánh công bằng.

TASK: giống mlp.py ("multiclass" | "binary" | "binary_no_enroll")
"""
import itertools
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split

# ======================= CẤU HÌNH =======================
TASK = "multiclass"
DATA_PATH = "dataset.csv"
SEED = 42

# Lưới siêu tham số, chọn theo macro-F1 trên tập validation
PARAM_GRID = {
    "n_estimators": [300, 600],
    "max_depth": [None, 10, 20],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", 0.3],
}

# ======================= ĐỌC DỮ LIỆU =======================
df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

if TASK == "binary":
    df["y"] = (df["Target"] == "Dropout").astype(int)
    class_names = ["Not Dropout", "Dropout"]
elif TASK == "binary_no_enroll":
    df = df[df["Target"] != "Enrolled"].reset_index(drop=True)
    df["y"] = (df["Target"] == "Dropout").astype(int)
    class_names = ["Graduate", "Dropout"]
elif TASK == "multiclass":
    class_names = ["Dropout", "Enrolled", "Graduate"]
    df["y"] = df["Target"].map({c: i for i, c in enumerate(class_names)})
else:
    raise ValueError(TASK)

n_classes = len(class_names)
X = df.drop(columns=["Target", "y"])
y = df["y"].values
print(f"Số mẫu: {len(df)}, số đặc trưng: {X.shape[1]}")

# ======================= CHIA TẬP (giống hệt mlp.py) =======================
X_train, X_tmp, y_train, y_tmp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=SEED)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)
print(f"Train/Val/Test: {len(y_train)}/{len(y_val)}/{len(y_test)}")

# Tiền xử lý: KHÔNG cần chuẩn hóa hay one-hot.
# Cây quyết định chia theo ngưỡng nên không phụ thuộc thang đo; các cột phân loại
# mã hóa bằng số vẫn dùng được trực tiếp (cây có thể tách nhiều lần để cô lập 1 mã).

# ======================= TÌM SIÊU THAM SỐ TRÊN VALIDATION =======================
keys = list(PARAM_GRID)
best_f1, best_params = -1.0, None
print(f"\nThử {np.prod([len(v) for v in PARAM_GRID.values()])} bộ siêu tham số...")
for values in itertools.product(*PARAM_GRID.values()):
    params = dict(zip(keys, values))
    rf = RandomForestClassifier(**params, class_weight="balanced_subsample",
                                random_state=SEED, n_jobs=-1)
    rf.fit(X_train, y_train)
    f1 = f1_score(y_val, rf.predict(X_val), average="macro")
    if f1 > best_f1:
        best_f1, best_params = f1, params
print(f"Bộ tốt nhất: {best_params} | val macro-F1 = {best_f1:.4f}")

# ======================= HUẤN LUYỆN MÔ HÌNH CUỐI =======================
# Chỉ train trên tập train (giống MLP) để so sánh công bằng
start = time.perf_counter()
model = RandomForestClassifier(**best_params, class_weight="balanced_subsample",
                               random_state=SEED, n_jobs=-1)
model.fit(X_train, y_train)
train_time = time.perf_counter() - start

train_acc = accuracy_score(y_train, model.predict(X_train))
val_acc = accuracy_score(y_val, model.predict(X_val))
print(f"Accuracy train = {train_acc:.4f}, val = {val_acc:.4f}")

# ======================= ĐÁNH GIÁ TRÊN TẬP TEST =======================
prob = model.predict_proba(X_test)
pred = prob.argmax(1)
print("\n----- KẾT QUẢ TEST: Random Forest -----")
print(classification_report(y_test, pred, target_names=class_names, digits=4))
cm = confusion_matrix(y_test, pred)
print("Confusion matrix (hàng = thật, cột = dự đoán):\n", cm)
auc = (roc_auc_score(y_test, prob[:, 1]) if n_classes == 2
       else roc_auc_score(y_test, prob, multi_class="ovr"))
info = {
    "best_params": best_params,
    "best_val_macro_f1": best_f1,
    "train_accuracy": train_acc,
    "time_s": train_time,
    "accuracy": accuracy_score(y_test, pred),
    "macro_f1": f1_score(y_test, pred, average="macro"),
    "roc_auc": auc,
    "per_class_f1": dict(zip(class_names, f1_score(y_test, pred, average=None).tolist())),
    "confusion_matrix": cm.tolist(),
}
print(f"Accuracy {info['accuracy']:.4f} | Macro-F1 {info['macro_f1']:.4f} "
      f"| ROC-AUC {auc:.4f} | thời gian train {train_time:.1f}s")

# ======================= ĐỘ QUAN TRỌNG ĐẶC TRƯNG =======================
# Permutation importance trên tập validation: xáo trộn 1 cột, đo macro-F1 giảm bao nhiêu
perm = permutation_importance(model, X_val, y_val, scoring="f1_macro",
                              n_repeats=10, random_state=SEED, n_jobs=-1)
imp = pd.DataFrame({
    "feature": X.columns,
    "impurity": model.feature_importances_,
    "permutation": perm.importances_mean,
}).sort_values("permutation", ascending=False)
print("\nTop 10 đặc trưng quan trọng nhất (permutation importance):")
print(imp.head(10).to_string(index=False, float_format="%.4f"))
info["top_features"] = imp.head(10)[["feature", "permutation"]].values.tolist()

top = imp.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(top["feature"], top["permutation"], color="tab:green")
ax.set_xlabel("Mức giảm macro-F1 khi xáo trộn cột (validation)")
ax.set_title("Random Forest - Top 15 đặc trưng quan trọng nhất")
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(f"rf_feature_importance_{TASK}.png", dpi=120)
print(f"\nĐã lưu đồ thị: rf_feature_importance_{TASK}.png")

# ======================= LƯU KẾT QUẢ =======================
with open(f"results_rf_{TASK}.json", "w", encoding="utf-8") as f:
    json.dump({"task": TASK, "class_names": class_names,
               "models": {"Random Forest": info}}, f, ensure_ascii=False, indent=2)
print(f"Đã lưu kết quả: results_rf_{TASK}.json")

# ======================= XUẤT MÔ HÌNH RA ONNX =======================
import os

import onnxruntime as ort
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

os.makedirs("models", exist_ok=True)
path = f"models/random_forest_{TASK}.onnx"
onx = convert_sklearn(
    model,
    initial_types=[("features", FloatTensorType([None, X.shape[1]]))],  # 34 cột gốc
    options={type(model): {"zipmap": False}},  # xác suất trả về dạng mảng, không phải dict
)
with open(path, "wb") as f:
    f.write(onx.SerializeToString())

# Kiểm tra: chạy file ONNX và so với scikit-learn trên tập test
sess = ort.InferenceSession(path)
label_onnx, prob_onnx = sess.run(None, {"features": X_test.values.astype(np.float32)})
print(f"\nĐã xuất {path} ({os.path.getsize(path) / 1024 / 1024:.1f} MB) | "
      f"nhãn trùng với scikit-learn: {(label_onnx == pred).mean() * 100:.2f}% | "
      f"sai khác xác suất lớn nhất: {np.abs(prob_onnx - prob).max():.1e}")
