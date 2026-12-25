"""Phân tích dữ liệu cho mục Data analysis của report.

Chạy: python -m analysis.eda
PCA và K-means chỉ để phân tích, không đưa vào model dự đoán.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score
from sklearn.preprocessing import StandardScaler

import config

RESULTS = Path(__file__).parent / "results"
NUMERIC = ["max", "min", "wind", "rain", "humidi", "cloud", "pressure"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS / name, dpi=150)
    plt.close(fig)


def run():
    RESULTS.mkdir(exist_ok=True)
    raw = pd.read_csv(config.RAW_DATA, parse_dates=["date"]).set_index("date")

    # 1. Thống kê mô tả và chất lượng dữ liệu
    stats = raw[NUMERIC].describe().T
    stats["skew"] = raw[NUMERIC].skew()
    stats.to_csv(RESULTS / "describe.csv")
    print(stats.round(2).to_string())

    missing_days = pd.date_range(raw.index.min(), raw.index.max()).difference(raw.index)
    print(f"\nSố ngày: {len(raw)}, từ {raw.index.min():%Y-%m-%d} đến {raw.index.max():%Y-%m-%d}")
    print("Ngày thiếu:", [f"{d:%Y-%m-%d}" for d in missing_days])
    print("Ô trống:", int(raw.isna().sum().sum()))
    print("Ngày max >= 43°C:", int((raw["max"] >= 43).sum()))
    print(f"Tỷ lệ ngày mưa > {config.RAIN_THRESHOLD_MM} mm: "
          f"{(raw['rain'] > config.RAIN_THRESHOLD_MM).mean():.3f}")

    # 2. Theo mùa: nhiệt độ, lượng mưa, tỷ lệ ngày mưa theo tháng
    month = raw.index.month
    monthly = pd.DataFrame({
        "max": raw["max"].groupby(month).mean(),
        "min": raw["min"].groupby(month).mean(),
        "rain_mm_per_day": raw["rain"].groupby(month).mean(),
        "rain_day_rate": (raw["rain"] > config.RAIN_THRESHOLD_MM).groupby(month).mean(),
    })
    monthly.to_csv(RESULTS / "monthly.csv", index_label="month")
    print("\n" + monthly.round(2).to_string())

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
    left.plot(monthly.index, monthly["max"], marker="o", label="Maximum")
    left.plot(monthly.index, monthly["min"], marker="o", label="Minimum")
    left.set_xlabel("Month")
    left.set_ylabel("Mean temperature (°C)")
    left.legend()
    right.bar(monthly.index, monthly["rain_day_rate"])
    right.set_xlabel("Month")
    right.set_ylabel(f"Share of days with rain > {config.RAIN_THRESHOLD_MM} mm")
    save(fig, "monthly.png")

    # 3. Phân bố từng biến
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for ax, column in zip(axes.flat, NUMERIC):
        # Dữ liệu là số nguyên nên mỗi cột rộng 1 đơn vị, tránh khe hở giả; riêng mưa lệch mạnh
        bins = 40 if column == "rain" else np.arange(raw[column].min() - 0.5, raw[column].max() + 1.5)
        ax.hist(raw[column], bins=bins)
        ax.set_title(column)
    axes.flat[-1].axis("off")
    save(fig, "distributions.png")

    # 4. Trung bình theo năm (chỉ năm đủ dữ liệu, 2021 mới đến tháng 6)
    yearly = raw[raw.index.year < 2021][["max", "min", "rain"]].groupby(lambda d: d.year).mean()
    yearly.to_csv(RESULTS / "yearly.csv", index_label="year")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(yearly.index, yearly["max"], marker="o", label="Maximum")
    ax.plot(yearly.index, yearly["min"], marker="o", label="Minimum")
    ax.set_xlabel("Year")
    ax.set_ylabel("Mean temperature (°C)")
    ax.legend()
    save(fig, "yearly.png")

    # 5. Tương quan giữa các feature và với hai nhãn (dùng data_ready.csv)
    ready = pd.read_csv(config.READY_DATA)
    columns = config.FEATURES + ["max_tomorrow", "rain_label"]
    corr = ready[columns].corr()
    corr.to_csv(RESULTS / "correlation.csv")
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(columns)), columns, rotation=90)
    ax.set_yticks(range(len(columns)), columns)
    for i in range(len(columns)):
        for j in range(len(columns)):
            ax.text(j, i, f"{corr.iloc[i, j]:.1f}", ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=ax)
    save(fig, "correlation.png")
    for target in ("max_tomorrow", "rain_label"):
        print(f"\nTương quan với {target}:")
        print(corr[target][config.FEATURES].sort_values(key=abs, ascending=False).round(2).to_string())

    # 6. PCA trên các biến đã chuẩn hoá (mưa lệch mạnh nên lấy log1p)
    X = raw[NUMERIC].copy()
    X["rain"] = np.log1p(X["rain"])
    Z = StandardScaler().fit_transform(X)
    pca = PCA().fit(Z)
    ratio = pca.explained_variance_ratio_
    loadings = pd.DataFrame(pca.components_[:2].T, index=NUMERIC, columns=["PC1", "PC2"])
    loadings.to_csv(RESULTS / "pca_loadings.csv")
    print("\nPCA phương sai giải thích:", ratio.round(3), "cộng dồn:", ratio.cumsum().round(3))
    print(loadings.round(2).to_string())

    # 7. K-means: chọn k theo Davies-Bouldin (càng nhỏ càng tốt)
    scores = {}
    for k in range(2, 7):
        labels = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE).fit_predict(Z)
        scores[k] = davies_bouldin_score(Z, labels)
    best_k = min(scores, key=scores.get)
    print("\nDavies-Bouldin:", {k: round(v, 3) for k, v in scores.items()}, "-> chọn k =", best_k)
    labels = KMeans(n_clusters=best_k, n_init=10, random_state=config.RANDOM_STATE).fit_predict(Z)
    clusters = raw[NUMERIC].groupby(labels).mean()
    clusters["days"] = pd.Series(labels).value_counts().sort_index().to_numpy()
    clusters.to_csv(RESULTS / "clusters.csv", index_label="cluster")
    print(clusters.round(1).to_string())

    points = pca.transform(Z)
    fig, ax = plt.subplots(figsize=(7, 5))
    for k in range(best_k):
        ax.scatter(*points[labels == k, :2].T, s=5, label=f"Cluster {k}")
    ax.set_xlabel(f"PC1 ({ratio[0]:.0%})")
    ax.set_ylabel(f"PC2 ({ratio[1]:.0%})")
    ax.legend()
    save(fig, "clusters_pca.png")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    run()
