"""
Tóm tắt & khám phá dữ liệu (EDA) cho dataset.csv.
In thống kê ra màn hình và lưu các đồ thị vào thư mục eda/.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

DATA_PATH = "dataset.csv"
OUT_DIR = "eda"
SEED = 42
CLASS_ORDER = ["Dropout", "Enrolled", "Graduate"]
CLASS_COLORS = {"Dropout": "tab:red", "Enrolled": "tab:orange", "Graduate": "tab:green"}

os.makedirs(OUT_DIR, exist_ok=True)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# ======================= ĐỌC DỮ LIỆU =======================
df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
X = df.drop(columns="Target")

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
numeric_cols = [c for c in X.columns if c not in categorical_cols + binary_cols]

# ======================= 1. TỔNG QUAN =======================
section("1. TỔNG QUAN")
print(f"Số mẫu        : {df.shape[0]}")
print(f"Số đặc trưng  : {X.shape[1]} (+ 1 cột nhãn 'Target')")
print(f"  - Phân loại : {len(categorical_cols)}")
print(f"  - Nhị phân  : {len(binary_cols)}")
print(f"  - Số        : {len(numeric_cols)}")
print(f"Giá trị thiếu : {int(df.isna().sum().sum())}")
print(f"Dòng trùng    : {int(df.duplicated().sum())}")
print("Kiểu dữ liệu  :", dict(X.dtypes.astype(str).value_counts()))

# ======================= 2. NHÃN =======================
section("2. PHÂN BỐ NHÃN (Target)")
counts = df["Target"].value_counts().reindex(CLASS_ORDER)
target_tbl = pd.DataFrame({"Số mẫu": counts,
                           "Tỉ lệ (%)": (counts / len(df) * 100).round(2)})
print(target_tbl.to_string())
print(f"Tỉ lệ lớp lớn nhất / nhỏ nhất: {counts.max() / counts.min():.2f} -> mất cân bằng")

# ======================= 3. ĐẶC TRƯNG SỐ =======================
section("3. THỐNG KÊ ĐẶC TRƯNG SỐ")
num_stats = X[numeric_cols].describe().T[["mean", "std", "min", "50%", "max"]]
num_stats["skew"] = X[numeric_cols].skew()
num_stats["% bằng 0"] = (X[numeric_cols] == 0).mean() * 100
print(num_stats.round(2).to_string())
skewed = num_stats.index[num_stats["skew"].abs() > 2].tolist()
print(f"\nCột lệch mạnh (|skew| > 2): {skewed}")

# Trường hợp đặc biệt: không đăng ký môn nào ở HK2 nhưng vẫn có trong dữ liệu
no_enroll = (df["Curricular units 2nd sem (enrolled)"] == 0)
print(f"\nSinh viên không đăng ký môn nào ở HK2: {no_enroll.sum()} "
      f"({no_enroll.mean() * 100:.1f}%), trong đó "
      f"{(df.loc[no_enroll, 'Target'] == 'Dropout').mean() * 100:.1f}% là Dropout")

# ======================= 4. ĐẶC TRƯNG NHỊ PHÂN =======================
section("4. ĐẶC TRƯNG NHỊ PHÂN: tỉ lệ giá trị 1 và tỉ lệ Dropout theo từng giá trị")
rows = []
for c in binary_cols:
    rate = df.groupby(c)["Target"].apply(lambda s: (s == "Dropout").mean() * 100)
    rows.append({"Đặc trưng": c,
                 "% giá trị 1": X[c].mean() * 100,
                 "% Dropout khi = 0": rate.get(0, np.nan),
                 "% Dropout khi = 1": rate.get(1, np.nan)})
bin_tbl = pd.DataFrame(rows).set_index("Đặc trưng")
print(bin_tbl.round(1).to_string())

# ======================= 5. ĐẶC TRƯNG PHÂN LOẠI =======================
section("5. ĐẶC TRƯNG PHÂN LOẠI: số mã và mức độ tập trung")
rows = []
for c in categorical_cols:
    freq = X[c].value_counts(normalize=True)
    rows.append({"Đặc trưng": c,
                 "Số mã": X[c].nunique(),
                 "Mã phổ biến nhất": freq.index[0],
                 "% mã phổ biến nhất": freq.iloc[0] * 100,
                 "Số mã hiếm (<1%)": int((freq < 0.01).sum())})
cat_tbl = pd.DataFrame(rows).set_index("Đặc trưng")
print(cat_tbl.round(1).to_string())
print(f"\nOne-hot đầy đủ sẽ tạo {int(cat_tbl['Số mã'].sum())} cột; "
      f"{int(cat_tbl['Số mã hiếm (<1%)'].sum())} mã hiếm nên gộp lại.")

# ======================= 6. TRUNG BÌNH THEO NHÃN =======================
section("6. TRUNG BÌNH MỘT SỐ ĐẶC TRƯNG THEO NHÃN")
key_cols = [
    "Age at enrollment", "Tuition fees up to date", "Debtor", "Scholarship holder",
    "Curricular units 1st sem (approved)", "Curricular units 1st sem (grade)",
    "Curricular units 2nd sem (approved)", "Curricular units 2nd sem (grade)",
]
print(df.groupby("Target")[key_cols].mean().reindex(CLASS_ORDER).T.round(2).to_string())

# ======================= 7. MỨC ĐỘ LIÊN QUAN VỚI NHÃN =======================
section("7. MUTUAL INFORMATION GIỮA TỪNG ĐẶC TRƯNG VÀ NHÃN")
discrete_mask = [c in categorical_cols + binary_cols for c in X.columns]
mi = pd.Series(mutual_info_classif(X, df["Target"], discrete_features=discrete_mask,
                                   random_state=SEED), index=X.columns)
mi = mi.sort_values(ascending=False)
print(mi.round(4).to_string())

# ======================= ĐỒ THỊ =======================
saved = []


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    saved.append(path)


# (1) Phân bố nhãn
fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(CLASS_ORDER, counts.values, color=[CLASS_COLORS[c] for c in CLASS_ORDER])
ax.bar_label(bars, labels=[f"{n}\n({n / len(df) * 100:.1f}%)" for n in counts.values],
             padding=2)
ax.set_ylim(0, counts.max() * 1.2)
ax.set_title("Phân bố nhãn Target")
ax.set_ylabel("Số sinh viên")
save(fig, "01_target_distribution.png")

# (2) Histogram các đặc trưng số
n = len(numeric_cols)
ncols = 4
fig, axes = plt.subplots(int(np.ceil(n / ncols)), ncols, figsize=(16, 3 * np.ceil(n / ncols)))
for ax, c in zip(axes.flat, numeric_cols):
    ax.hist(X[c], bins=30, color="tab:blue", alpha=0.8)
    ax.set_title(c, fontsize=9)
    ax.tick_params(labelsize=7)
for ax in axes.flat[n:]:
    ax.axis("off")
fig.suptitle("Phân bố các đặc trưng số", fontsize=13)
save(fig, "02_numeric_histograms.png")

# (3) Boxplot đặc trưng quan trọng theo nhãn
box_cols = ["Age at enrollment",
            "Curricular units 1st sem (approved)", "Curricular units 1st sem (grade)",
            "Curricular units 2nd sem (approved)", "Curricular units 2nd sem (grade)",
            "Curricular units 2nd sem (evaluations)"]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, c in zip(axes.flat, box_cols):
    data = [df.loc[df["Target"] == t, c] for t in CLASS_ORDER]
    bp = ax.boxplot(data, patch_artist=True, showfliers=False,
                    medianprops={"color": "black", "linewidth": 1.5})
    ax.set_xticks(range(1, len(CLASS_ORDER) + 1), CLASS_ORDER)
    for patch, t in zip(bp["boxes"], CLASS_ORDER):
        patch.set_facecolor(CLASS_COLORS[t]); patch.set_alpha(0.6)
    ax.set_title(c, fontsize=10)
    ax.grid(axis="y", alpha=0.3)
fig.suptitle("Phân bố đặc trưng theo nhãn (không vẽ ngoại lai)", fontsize=13)
save(fig, "03_key_features_by_target.png")

# (4) Tỉ lệ nhãn theo từng đặc trưng nhị phân
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, c in zip(axes.flat, binary_cols):
    ct = pd.crosstab(df[c], df["Target"], normalize="index")[CLASS_ORDER] * 100
    left = np.zeros(len(ct))
    for t in CLASS_ORDER:
        ax.barh([f"{c.split()[0]}={v}" for v in ct.index], ct[t], left=left,
                color=CLASS_COLORS[t], label=t)
        left += ct[t].values
    ax.set_title(f"{c}\n(n=1: {int(X[c].sum())})", fontsize=9)
    ax.set_xlim(0, 100)
    ax.tick_params(labelsize=8)
axes.flat[0].legend(fontsize=8, loc="lower left")
fig.suptitle("Tỉ lệ (%) Dropout / Enrolled / Graduate theo đặc trưng nhị phân", fontsize=13)
save(fig, "04_binary_features_vs_target.png")

# (5) Ma trận tương quan các đặc trưng số
corr = X[numeric_cols].corr()
fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
short = [c.replace("Curricular units ", "CU ") for c in numeric_cols]
ax.set_xticks(range(len(short)), short, rotation=90, fontsize=8)
ax.set_yticks(range(len(short)), short, fontsize=8)
for i in range(len(corr)):
    for j in range(len(corr)):
        if abs(corr.iloc[i, j]) >= 0.5 and i != j:
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("Tương quan Pearson giữa các đặc trưng số (ghi số khi |r| ≥ 0.5)")
save(fig, "05_correlation_heatmap.png")

# (6) Mutual information
top = mi.head(20).iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(top.index, top.values, color="tab:purple")
ax.set_xlabel("Mutual information với Target")
ax.set_title("Top 20 đặc trưng liên quan nhất tới nhãn")
ax.grid(axis="x", alpha=0.3)
save(fig, "06_mutual_information.png")

section("ĐÃ LƯU ĐỒ THỊ")
for p in saved:
    print(" -", p)

# Cặp đặc trưng tương quan rất cao (gợi ý dư thừa thông tin)
section("CẶP ĐẶC TRƯNG SỐ TƯƠNG QUAN CAO (|r| ≥ 0.8)")
pairs = [(numeric_cols[i], numeric_cols[j], corr.iloc[i, j])
         for i in range(len(numeric_cols)) for j in range(i + 1, len(numeric_cols))
         if abs(corr.iloc[i, j]) >= 0.8]
for a, b, r in sorted(pairs, key=lambda p: -abs(p[2])):
    print(f"{r:+.2f}  {a}  <->  {b}")
