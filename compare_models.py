"""
So sánh MLP và Random Forest trên cùng tập test.
Chạy mlp.py và randomForest.py trước để sinh các file results_*.json.
"""
import json

import matplotlib.pyplot as plt
import numpy as np

TASK = "multiclass"

models, class_names = {}, None
for path in [f"results_mlp_{TASK}.json", f"results_rf_{TASK}.json"]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    class_names = data["class_names"]
    models.update(data["models"])

# ======================= BASELINE: luôn đoán lớp đông nhất =======================
# Mô hình "ngốc" để làm mốc: không học gì, luôn trả về lớp chiếm nhiều nhất.
# Dùng để thấy vì sao accuracy dễ gây hiểu lầm khi dữ liệu mất cân bằng.
support = np.array(next(iter(models.values()))["confusion_matrix"]).sum(axis=1)
major = int(support.argmax())
per_class_f1 = {c: 0.0 for c in class_names}
precision = support[major] / support.sum()            # recall của lớp đó = 1
per_class_f1[class_names[major]] = 2 * precision / (precision + 1)
baseline = {"accuracy": precision, "macro_f1": np.mean(list(per_class_f1.values())),
            "roc_auc": 0.5, "per_class_f1": per_class_f1, "time_s": 0.0}
models = {f"Baseline (luôn đoán {class_names[major]})": baseline, **models}

# ======================= BẢNG SO SÁNH =======================
header = f"{'Mô hình':<30}{'Accuracy':>10}{'Macro-F1':>10}{'ROC-AUC':>9}"
header += "".join(f"{'F1 ' + c:>14}" for c in class_names) + f"{'Time(s)':>9}"
print(header)
print("-" * len(header))
for name, m in models.items():
    row = f"{name:<30}{m['accuracy']:>10.4f}{m['macro_f1']:>10.4f}{m['roc_auc']:>9.4f}"
    row += "".join(f"{m['per_class_f1'][c]:>14.4f}" for c in class_names)
    row += f"{m['time_s']:>9.1f}"
    print(row)

# ======================= ĐỒ THỊ =======================
cm_models = {n: m for n, m in models.items() if "confusion_matrix" in m}
# Bố cục 2 hàng: biểu đồ cột ở trên (rộng), các confusion matrix ở dưới
fig = plt.figure(figsize=(12, 9))
gs = fig.add_gridspec(2, len(cm_models), height_ratios=[1.15, 1])
ax_bar = fig.add_subplot(gs[0, :])
cm_axes = [fig.add_subplot(gs[1, i]) for i in range(len(cm_models))]

# (1) Biểu đồ cột các chỉ số
metrics = ["accuracy", "macro_f1", "roc_auc"] + [f"F1 {c}" for c in class_names]
labels = ["Accuracy", "Macro-F1", "ROC-AUC"] + [f"F1\n{c}" for c in class_names]
x = np.arange(len(metrics))
w = 0.8 / len(models)
for i, (name, m) in enumerate(models.items()):
    vals = [m[k] if k in m else m["per_class_f1"][k[3:]] for k in metrics]
    color = "lightgray" if name.startswith("Baseline") else None
    bars = ax_bar.bar(x + (i - (len(models) - 1) / 2) * w, vals, w, label=name,
                       color=color)
    ax_bar.bar_label(bars, fmt="%.2f", fontsize=8, padding=1)
ax_bar.set_xticks(x, labels, fontsize=10)
ax_bar.set_ylim(0, 1.05)
ax_bar.set_title("Chỉ số trên tập test")
ax_bar.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17),
              ncol=len(models), frameon=False)
ax_bar.grid(axis="y", alpha=0.3)

# (2) Confusion matrix từng mô hình
for ax, (name, m) in zip(cm_axes, cm_models.items()):
    cm = np.array(m["confusion_matrix"])
    ax.imshow(cm, cmap="Blues")
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            ax.text(c, r, cm[r, c], ha="center", va="center", fontsize=12,
                    color="white" if cm[r, c] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(class_names)), class_names, fontsize=9)
    ax.set_yticks(range(len(class_names)), class_names, fontsize=9)
    ax.set_xlabel("Dự đoán"); ax.set_ylabel("Thực tế")
    ax.set_title(name, fontsize=11)

plt.tight_layout()
out_png = f"model_comparison_{TASK}.png"
plt.savefig(out_png, dpi=120)
print(f"\nĐã lưu đồ thị: {out_png}")
