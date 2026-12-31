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
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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
    ax1.set_xticks(k_vals)
    ax1.set_title("Phương pháp khuỷu tay (Elbow)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Số cụm k")
    ax1.set_ylabel("Inertia (SSE nội cụm)")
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


def main() -> None:
    """Run KMeans k-selection evaluation (step 7.1) and save metrics and plot."""
    config.ensure_dirs()
    _, X = load_cluster_data()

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

    plot_elbow_silhouette(metrics_df)


if __name__ == "__main__":
    main()

