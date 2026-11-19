"""
MLP dự đoán kết quả học tập của sinh viên (Dropout / Enrolled / Graduate)
PyTorch + scikit-learn. So sánh 2 optimizer: AdamW và SGD + momentum 0.9.

TASK:
    "multiclass"       : 3 lớp Dropout / Enrolled / Graduate (mặc định)
    "binary"           : Dropout (1) vs Không Dropout (0) - gộp Graduate + Enrolled
    "binary_no_enroll" : Dropout (1) vs Graduate (0)      - bỏ các mẫu Enrolled
"""
import copy
import json
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

# ======================= CẤU HÌNH =======================
TASK = "multiclass"
DATA_PATH = "dataset.csv"
SEED = 42
HIDDEN = [64, 32]       # 2 lớp ẩn
DROPOUT = 0.3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 64
MAX_EPOCHS = 200
PATIENCE = 15            # early stopping

# Các optimizer đem so sánh (cùng kiến trúc, cùng khởi tạo, cùng dữ liệu)
OPTIMIZERS = {
    "AdamW": lambda params: torch.optim.AdamW(params, lr=1e-3,
                                              weight_decay=WEIGHT_DECAY),
    "SGD+Momentum": lambda params: torch.optim.SGD(params, lr=1e-2, momentum=0.9,
                                                   weight_decay=WEIGHT_DECAY),
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


set_seed(SEED)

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
print("Phân bố nhãn:", {c: int(n) for c, n in zip(class_names, np.bincount(y))})

# ======================= NHÓM ĐẶC TRƯNG =======================
categorical_cols = [
    "Marital status", "Application mode", "Course", "Previous qualification",
    "Nacionality", "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation",
]
binary_cols = [
    "Daytime/evening attendance", "Displaced", "Educational special needs",
    "Debtor", "Tuition fees up to date", "Gender", "Scholarship holder",
    "International",
]
skewed_cols = [  # lệch phải mạnh -> log1p trước khi scale
    "Age at enrollment",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (without evaluations)",
]
numeric_cols = [c for c in X.columns
                if c not in categorical_cols + binary_cols + skewed_cols]
assert len(categorical_cols + binary_cols + skewed_cols + numeric_cols) == X.shape[1]

# ======================= CHIA TẬP (stratified 70/15/15) =======================
X_train, X_tmp, y_train, y_tmp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=SEED)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)

# ======================= TIỀN XỬ LÝ (fit CHỈ trên train) =======================
preprocess = ColumnTransformer([
    # One-hot; mã xuất hiện < 1% gộp thành nhóm "infrequent"
    ("cat", OneHotEncoder(min_frequency=0.01, handle_unknown="infrequent_if_exist",
                          sparse_output=False), categorical_cols),
    ("bin", "passthrough", binary_cols),
    ("skew", Pipeline([("log", FunctionTransformer(np.log1p)),
                       ("scale", StandardScaler())]), skewed_cols),
    ("num", StandardScaler(), numeric_cols),
])
X_train_p = preprocess.fit_transform(X_train).astype(np.float32)
X_val_p = preprocess.transform(X_val).astype(np.float32)
X_test_p = preprocess.transform(X_test).astype(np.float32)
input_dim = X_train_p.shape[1]
print(f"Số chiều đầu vào sau tiền xử lý: {input_dim}")
print(f"Train/Val/Test: {len(y_train)}/{len(y_val)}/{len(y_test)}")


def to_tensor(Xa, ya):
    yt = torch.tensor(ya, dtype=torch.float32 if n_classes == 2 else torch.long)
    return TensorDataset(torch.from_numpy(Xa), yt)


train_ds = to_tensor(X_train_p, y_train)
val_loader = DataLoader(to_tensor(X_val_p, y_val), batch_size=512)
test_loader = DataLoader(to_tensor(X_test_p, y_test), batch_size=512)


# ======================= MÔ HÌNH =======================
class MLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, p_drop):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(),
                       nn.Dropout(p_drop)]
            prev = h
        layers.append(nn.Linear(prev, out_dim))  # logits (sigmoid/softmax nằm trong loss)
        self.net = nn.Sequential(*layers)
        for m in self.modules():                 # khởi tạo He cho ReLU
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        out = self.net(x)
        return out.squeeze(1) if out.shape[1] == 1 else out


out_dim = 1 if n_classes == 2 else n_classes

# Loss có trọng số để xử lý mất cân bằng lớp
weights = compute_class_weight("balanced", classes=np.arange(n_classes), y=y_train)
if n_classes == 2:
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(weights[1] / weights[0], dtype=torch.float32))
else:
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))


@torch.no_grad()
def predict(model, loader):
    model.eval()
    losses, probs, ys = [], [], []
    for xb, yb in loader:
        logits = model(xb)
        losses.append(criterion(logits, yb).item() * len(yb))
        p = torch.sigmoid(logits) if n_classes == 2 else torch.softmax(logits, 1)
        probs.append(p.numpy())
        ys.append(yb.numpy())
    probs, ys = np.concatenate(probs), np.concatenate(ys).astype(int)
    preds = (probs >= 0.5).astype(int) if n_classes == 2 else probs.argmax(1)
    return sum(losses) / len(ys), probs, preds, ys


# ======================= HUẤN LUYỆN =======================
def train(opt_name, make_optimizer):
    """Huấn luyện 1 mô hình với optimizer cho trước, trả về model tốt nhất + lịch sử."""
    set_seed(SEED)  # cùng trọng số khởi tạo & cùng thứ tự batch cho mọi optimizer
    model = MLP(input_dim, HIDDEN, out_dim, DROPOUT)
    optimizer = make_optimizer(model.parameters())
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min",
                                                           factor=0.5, patience=5)
    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))

    history = {"train_loss": [], "val_loss": [], "val_f1": []}
    best_val, best_state, best_epoch, wait = float("inf"), None, 0, 0
    start = time.perf_counter()

    print(f"\n========== Huấn luyện với {opt_name} ==========")
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(yb)
        train_loss = total / len(train_ds)

        val_loss, _, val_pred, val_y = predict(model, val_loader)
        val_f1 = f1_score(val_y, val_pred, average="macro")
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_f1"].append(val_f1)
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d} | train {train_loss:.4f} | val {val_loss:.4f} "
                  f"| val macro-F1 {val_f1:.4f} | lr {optimizer.param_groups[0]['lr']:.1e}")

        if val_loss < best_val - 1e-4:
            best_val, best_epoch, wait = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"Early stopping tại epoch {epoch}")
                break

    model.load_state_dict(best_state)
    info = {"best_epoch": best_epoch, "best_val_loss": best_val,
            "epochs_run": len(history["train_loss"]),
            "time_s": time.perf_counter() - start}
    return model, history, info


def evaluate(model, opt_name):
    _, prob, pred, yt = predict(model, test_loader)
    print(f"\n----- KẾT QUẢ TEST: {opt_name} -----")
    print(classification_report(yt, pred, target_names=class_names, digits=4))
    print("Confusion matrix (hàng = thật, cột = dự đoán):\n", confusion_matrix(yt, pred))
    auc = (roc_auc_score(yt, prob) if n_classes == 2
           else roc_auc_score(yt, prob, multi_class="ovr"))
    return {"accuracy": accuracy_score(yt, pred),
            "macro_f1": f1_score(yt, pred, average="macro"),
            "roc_auc": auc,
            "per_class_f1": dict(zip(class_names,
                                     f1_score(yt, pred, average=None).tolist())),
            "confusion_matrix": confusion_matrix(yt, pred).tolist()}


results = {}
for name, make_opt in OPTIMIZERS.items():
    model, history, info = train(name, make_opt)
    info.update(evaluate(model, name))
    results[name] = {"history": history, "info": info, "model": model}

# ======================= BẢNG SO SÁNH =======================
print("\n================ SO SÁNH OPTIMIZER ================")
print(f"{'Optimizer':<14}{'Best ep':>8}{'Epochs':>8}{'Val loss':>10}"
      f"{'Acc':>8}{'MacroF1':>9}{'AUC':>8}{'Time(s)':>9}")
for name, r in results.items():
    i = r["info"]
    print(f"{name:<14}{i['best_epoch']:>8}{i['epochs_run']:>8}{i['best_val_loss']:>10.4f}"
          f"{i['accuracy']:>8.4f}{i['macro_f1']:>9.4f}{i['roc_auc']:>8.4f}{i['time_s']:>9.1f}")

# ======================= ĐỒ THỊ HỘI TỤ =======================
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
colors = {"AdamW": "tab:blue", "SGD+Momentum": "tab:orange"}
for name, r in results.items():
    h, c = r["history"], colors.get(name)
    ax[0].plot(h["train_loss"], color=c, label=name)
    ax[1].plot(h["val_loss"], color=c, label=name)
    ax[1].axvline(r["info"]["best_epoch"] - 1, color=c, ls=":", lw=1)
    ax[2].plot(h["val_f1"], color=c, label=name)
for a, title in zip(ax, ["Train loss", "Validation loss (vạch chấm = best epoch)",
                         "Validation macro-F1"]):
    a.set_title(title); a.set_xlabel("Epoch"); a.legend(); a.grid(alpha=0.3)
plt.tight_layout()
out_png = f"optimizer_comparison_{TASK}.png"
plt.savefig(out_png, dpi=120)
print(f"\nĐã lưu đồ thị: {out_png}")

# ======================= LƯU KẾT QUẢ (dùng cho compare_models.py) =======================
with open(f"results_mlp_{TASK}.json", "w", encoding="utf-8") as f:
    json.dump({"task": TASK, "class_names": class_names, "hidden": HIDDEN,
               "models": {f"MLP ({n})": r["info"] for n, r in results.items()}},
              f, ensure_ascii=False, indent=2)
print(f"Đã lưu kết quả: results_mlp_{TASK}.json")

# ======================= XUẤT MÔ HÌNH RA ONNX =======================
import os

import joblib
import onnxruntime as ort


class WithProb(nn.Module):
    """Bọc MLP để file ONNX trả ra XÁC SUẤT thay vì logits."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        z = self.net(x)
        return torch.sigmoid(z) if n_classes == 2 else torch.softmax(z, dim=1)


os.makedirs("models", exist_ok=True)
# Bộ tiền xử lý (one-hot, log1p, chuẩn hóa) phải đi kèm: ONNX nhận đầu vào ĐÃ tiền xử lý
joblib.dump(preprocess, "models/mlp_preprocess.joblib")
print("\nĐã lưu bộ tiền xử lý: models/mlp_preprocess.joblib")

for name, r in results.items():
    path = f"models/mlp_{name.lower().replace('+', '_')}_{TASK}.onnx"
    wrapped = WithProb(r["model"]).eval()
    torch.onnx.export(
        wrapped, (torch.from_numpy(X_test_p[:2]),), path,
        input_names=["features"], output_names=["probabilities"],
        dynamic_shapes={"x": {0: torch.export.Dim("batch")}},  # batch size tùy ý
        dynamo=True, external_data=False,
    )
    # Kiểm tra: chạy file ONNX và so với PyTorch trên tập test
    sess = ort.InferenceSession(path)
    p_onnx = sess.run(None, {"features": X_test_p})[0]
    with torch.no_grad():
        p_torch = wrapped(torch.from_numpy(X_test_p)).numpy()
    print(f"Đã xuất {path} ({os.path.getsize(path) / 1024:.0f} KB) | "
          f"sai khác lớn nhất so với PyTorch: {np.abs(p_onnx - p_torch).max():.1e}")
