"""Cluster Hanoi rental listings into market segments using KMeans"""

from __future__ import annotations

import logging
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns 
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.utils import save_figure, setup_plot_style

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt = "%H:%M:%S",
)

logger = logging.getLogger(__name__)

# Selected k=4 over k=3 because of clearest Elbow bend (-22.8% -> -11.3% inertia drop)
# Highest CH score, lower DB
# Avoid merging 54.9% of urban listings into one oversized cluster
OPTIMAL_K: int = 4

CLUSTER_FEATURES_LABELS: dict[str, str] = {
    "price_million": "Giá thuê",
    "area_m2": "Diện tích",
    "amenity_count": "Số tiện ích",
    "thang_may": "Thang máy",
    "is_urban": "Nội thành"
}

CLUSTER_PALETTE: list[str] = ["#2b6cb0", "#dd6b20", "#2f855a", "#805ad5"]

CLUSTER_NAMES: dict[int, str] = {
    0: "Nội thành bình dân (phòng nhỏ)",
    1: "Ngoại thành",
    2: "Nội thành trung cấp (rộng, không thang máy)",
    3: "Nội thành CCMN (có thang máy, đủ đồ)",
}

def load_cluster_data(path: Path = config.PROCESSED_DATA_FILE,) ->  tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load cleaned DataFrame and extract the clustering feature matrix
    """
    df = pd.read_csv(path, encoding="utf-8-sig")
    X = df[config.CLUSTER_FEATURES].copy()
    logger.info("Loaded %s for clustering: X shape = %s", path.name, X.shape)
    return df, X

def build_kmeans_pipeline(k: int) -> Pipeline:
    """
    Build a StandardScaler + KMeans Pipeline for a given number of clusters k
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE,)),
    ])

def evaluate_k_range(
    X: pd.DataFrame,
    k_values: range = range(2, 9),
) -> pd.DataFrame:
    """
    Fit KMeans for each k and compute Inertia, Silhouette, DB and CH scores
    """
    rows: list[dict[str, float | int]] = []

    for k in k_values:
        pipe = build_kmeans_pipeline(k)
        pipe.fit(X)

        X_scaled = pipe.named_steps["scaler"].transform(X)
        kmeans = pipe.named_steps["kmeans"]
        labels = kmeans.labels_

        rows.append({
            "k": k,
            "inertia": float(kmeans.inertia_),
            "silhouette": float(silhouette_score(X_scaled, labels)),
            "davies_bouldin": float(davies_bouldin_score(X_scaled, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(X_scaled, labels)),
        })

    return pd.DataFrame(rows)

def plot_elbow_silhouette(
    metrics_df: pd.DataFrame,
    chosen_k: int = OPTIMAL_K,
    filename: str = "cluster_01_elbow_silhouette.png",
) -> Path:
    """
    Plot Elbow (Inertia) and Silhouette score side by side across k
    """
    setup_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    k_vals = metrics_df["k"]
    
    # Elbow curve
    ax1.plot(k_vals, metrics_df["inertia"], "o-", color="#2b6cb0", linewidth=2, markersize=7)
    chosen_row = metrics_df.loc[metrics_df["k"] == chosen_k].iloc[0]
    ax1.axvline(chosen_k, color="#dd6b20", linestyle="--", linewidth=1.2, alpha=0.8)
    ax1.scatter(
        [chosen_k],
        [float(chosen_row["inertia"])],
        color="#dd6b20",
        s=90,
        zorder=5,
        label=f"Chọn: k={chosen_k}"
    )
    ax1.set_xticks(k_vals)
    ax1.set_title("Phương pháp khuỷu tay (Elbow)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Số cụm k")
    ax1.set_ylabel("Inertia (SSE nội cụm)")
    ax1.legend(loc="best")
    ax1.grid(True, alpha=0.3)

    # Silhouette curve
    sil_vals = metrics_df["silhouette"]
    ax2.plot(k_vals, sil_vals, "s-", color="#2f855a", linewidth=2, markersize=7)
    best_idx = sil_vals.idxmax()
    best_k = int(metrics_df.loc[best_idx, "k"])
    best_sil = float(metrics_df.loc[best_idx, "silhouette"])
    ax2.axvline(best_k, color="#c53030", linestyle="--", linewidth=1.2, alpha=0.8)
    ax2.scatter([best_k], [best_sil], color="#c53030", s=90, zorder=5, label=f"Cao nhất: k={best_k}")
    for k_val, s_val in zip(k_vals, sil_vals):
        ax2.annotate(
            f"{s_val:.3f}",
            xy=(k_val, s_val),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85),
        )
    ax2.margins(y=0.18)
    ax2.set_xticks(k_vals)
    ax2.set_title("Điểm Silhouette trung bình theo k", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Số cụm k")
    ax2.set_ylabel("Silhouette Score (cao hơn tốt hơn)")
    ax2.legend(loc="best")
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Đánh giá số cụm k cho KMeans (k = 2..8)", fontsize=13, fontweight="bold")
    fig.tight_layout()

    output_path = save_figure(fig, filename)
    plt.close(fig)
    logger.info("Elbow & Silhouette plot saved to %s", output_path.name)
    return output_path

def fit_final_kmeans(
    X: pd.DataFrame,
    df: pd.DataFrame,
    k: int = OPTIMAL_K,
) -> tuple[Pipeline, pd.Series]:
    """
    Fit final K-means pipeline and reorder cluster IDs by ascending mean price
    """
    pipe = build_kmeans_pipeline(k)
    pipe.fit(X)

    kmeans = pipe.named_steps["kmeans"]
    raw_labels = kmeans.labels_

    # Order old cluster IDs from lowest to highest mean price
    order = pd.Series(df["price_million"].to_numpy()).groupby(raw_labels).mean().sort_values().index.to_numpy()

    # Reorder centroids in-place 
    kmeans.cluster_centers_ = np.ascontiguousarray(kmeans.cluster_centers_[order], dtype=kmeans.cluster_centers_.dtype,)

    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))
    kmeans.labels_ = inv_order[raw_labels].astype(raw_labels.dtype)

    # Sanity check: predict(X) must match reordered labels_ 100%
    predicted = pipe.predict(X)
    if not np.array_equal(predicted, kmeans.labels_):
        raise RuntimeError("Reordered cluster_centers_ do not match labels_ on X.")

    labels = pd.Series(kmeans.labels_, index=df.index, name="cluster")
    counts = labels.value_counts().sort_index().to_dict()
    logger.info("Fitted final KMeans (k=%d), cluster sizes: %s", k, counts)
    return pipe, labels

def plot_cluster_profiles(
    df: pd.DataFrame,
    labels: pd.Series,
    pipe: Pipeline,
    filename: str = "cluster_02_profiles.png",
) -> Path:
    """
    Plot 3-panel cluster profile figure
    1. Price boxplot, 2. PCA 2D projection with centroids, 3. Centroid z-score heatmap
    """
    setup_plot_style()
    k = int(pipe.named_steps["kmeans"].n_clusters)
    palette = CLUSTER_PALETTE[:k]

    plot_df = df[["price_million"]].copy()
    plot_df["cluster"] = labels.to_numpy()
    counts = plot_df["cluster"].value_counts().sort_index()
    cluster_ids = list(range(k))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 5.2))

    # Panel 1: Price distribution by cluster
    sns.boxplot(data=plot_df, x="cluster", y="price_million", hue="cluster", palette=palette, legend=False, width=0.55, ax=ax1)
    ax1.set_xticks(cluster_ids)
    ax1.set_xticklabels([f"Cụm {c}\n(n={counts[c]})" for c in cluster_ids])
    ax1.set_title("Phân bố giá thuê theo cụm", fontsize=12, fontweight="bold")
    ax1.set_xlabel("")
    ax1.set_ylabel("Giá thuê (triệu đồng/tháng)")
    ax1.grid(True, axis="y", alpha=0.3)

    # Panel 2: PCA 2D projection of all standardized features + centroids
    scaler = pipe.named_steps["scaler"]
    centers_z = pipe.named_steps["kmeans"].cluster_centers_
    X_scaled = scaler.transform(df[config.CLUSTER_FEATURES])

    pca = PCA(n_components=2, random_state=config.RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    centers_pca = pca.transform(centers_z)
    var_pc1, var_pc2 = pca.explained_variance_ratio_ * 100.0

    pca_df = pd.DataFrame(
        {"PC1": X_pca[:, 0], "PC2": X_pca[:, 1], "cluster": labels.to_numpy()}
    )
    sns.scatterplot(
        data=pca_df,
        x="PC1",
        y="PC2",
        hue="cluster",
        palette=palette,
        alpha=0.5,
        s=22,
        edgecolor="none",
        ax=ax2,
    )
    ax2.scatter(
        centers_pca[:, 0],
        centers_pca[:, 1],
        marker="X",
        s=180,
        color="black",
        edgecolor="white",
        linewidth=1.5,
        zorder=6,
        label="Tâm cụm",
    )
    ax2.set_title("Chiếu PCA 2D các cụm", fontsize=12, fontweight="bold")
    ax2.set_xlabel(f"PC1 ({var_pc1:.1f}% phương sai)")
    ax2.set_ylabel(f"PC2 ({var_pc2:.1f}% phương sai)")
    ax2.legend(title="Phân khúc", loc="best", fontsize=8.5)
    ax2.grid(True, alpha=0.3)

    # Panel 3: Standardized centroid profile heatmap (z-scores)
    feature_labels = [CLUSTER_FEATURES_LABELS.get(f, f) for f in config.CLUSTER_FEATURES]
    center_df = pd.DataFrame(centers_z, index=[f"Cụm {c}" for c in cluster_ids], columns=feature_labels,)

    sns.heatmap(center_df, annot=True, fmt=".2f", cmap="RdBu_r", center=0.0, linewidths=0.5, cbar_kws={"label": "Z-score"}, ax=ax3)
    ax3.set_title("Đặc trưng tâm cụm (Z-score)", fontsize=12, fontweight="bold")
    ax3.tick_params(axis="x", rotation=25)
    ax3.tick_params(axis="y", rotation=0)

    fig.suptitle(f"{k} phân khúc phòng trọ Hà Nội (KMeans, k = {k})", fontsize=14, fontweight="bold")
    fig.tight_layout()

    output_path = save_figure(fig, filename)
    plt.close(fig)
    logger.info("Cluster profiles saved to %s", output_path.name)
    return output_path

def summarize_clusters(
    df: pd.DataFrame,
    labels: pd.Series,
    filename: str = "cluster_summary.csv",
) -> pd.DataFrame:
    """
    Build and save a descriptive profile table for each cluster
    """
    clustered = df.copy()
    clustered["cluster"] = labels.to_numpy()
    total = len(clustered)

    rows: list[dict[str, object]] = []
    for cid, group in clustered.groupby("cluster", sort=True):
        cid_int = int(cid)
        top3 = ", ".join(
            f"{district} ({cnt})" for district, cnt in group["district"].value_counts().head(3).items()
        )

        rows.append({
            "cluster": cid_int,
            "segment_name": CLUSTER_NAMES.get(cid_int, f"Cụm {cid_int}"),
            "count": int(len(group)),
            "pct": round(len(group)/total*100.0, 1),
            "price_mean": round(float(group["price_million"].mean()), 2),
            "price_median": round(float(group["price_million"].median()), 2),
            "area_mean": round(float(group["area_m2"].mean()), 1),
            "area_median": round(float(group["area_m2"].median()), 1),
            "amenity_mean": round(float(group["amenity_count"].mean()), 2),
            "thang_may_pct": round(float(group["thang_may"].mean()*100.0), 1),
            "noi_that_pct": round(float(group["noi_that"].mean() * 100.0), 1),
            "is_urban_pct": round(float(group["is_urban"].mean() * 100.0), 1),
            "top3_districts": top3,
        })

    summary_df = pd.DataFrame(rows)

    output_path = config.TABLES_DIR / filename
    summary_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info("Cluster summary saved to %s", output_path.name)
    logger.info("Cluster profiles summary:\n%s", summary_df.to_string(index=False))
    return summary_df

def save_kmeans(
    pipe: Pipeline,
    X: pd.DataFrame,
    output_path: Path = config.KMEANS_MODEL_FILE,
) -> Path:
    """
    Saved the fitted KMeans Pipeline
    """
    joblib.dump(pipe, output_path)
    size_kb = output_path.stat().st_size/1024
    logger.info("Saved KMeans pipeline to %s (%.1f KB)", output_path.name, size_kb)

    loaded = joblib.load(output_path)

    orig_labels = pipe.predict(X)
    loaded_labels = loaded.predict(X)

    if not np.array_equal(orig_labels, loaded_labels):
        n_diff = int(np.sum(orig_labels != loaded_labels))
        raise ValueError(f"Loaded KMeans labels differ on {n_diff}/{len(X)} rows")

    return output_path

def main() -> None:
    """Run KMeans k-selection evaluation and profile plotting (steps 7.1-7.2)."""
    config.ensure_dirs()
    df, X = load_cluster_data()

    metrics_df = evaluate_k_range(X, k_values=range(2, 9))
    metrics_path = config.TABLES_DIR / "cluster_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    logger.info("Cluster metrics saved to %s", metrics_path.name)
    logger.info("KMeans evaluation (k = 2..8):\n%s", metrics_df.to_string(index=False))

    best_sil_row = metrics_df.loc[metrics_df["silhouette"].idxmax()]
    best_db_row = metrics_df.loc[metrics_df["davies_bouldin"].idxmin()]
    best_ch_row = metrics_df.loc[metrics_df["calinski_harabasz"].idxmax()]
    logger.info(
        "Best k by metric | Silhouette: k=%d (%.4f) | Davies-Bouldin: k=%d (%.4f) | Calinski-Harabasz: k=%d (%.2f)",
        int(best_sil_row["k"]),
        float(best_sil_row["silhouette"]),
        int(best_db_row["k"]),
        float(best_db_row["davies_bouldin"]),
        int(best_ch_row["k"]),
        float(best_ch_row["calinski_harabasz"]),
    )

    plot_elbow_silhouette(metrics_df, chosen_k=OPTIMAL_K)

    # Step 7.2: Fit final KMeans (ordered by mean price) and plot cluster profiles
    kmeans_pipe, labels = fit_final_kmeans(X, df, k=OPTIMAL_K)
    plot_cluster_profiles(df, labels, kmeans_pipe)

    # Step 7.3: Summarize cluster profiles and save table
    summarize_clusters(df, labels)

    # Step 7.4: Save Kmeans pipeline
    save_kmeans(kmeans_pipe, X)

if __name__ == "__main__":
    main()