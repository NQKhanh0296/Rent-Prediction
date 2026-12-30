"""Evaluate trained models on the test set.
Read data/processed/rent_clean.csv via src.train helpers (same 80/20 split),
fit all models on the full training set, evaluates them once on the test set,
and saves results.
"""

from __future__ import annotations

import logging
from pathlib import Path
import sys

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, KFold, learning_curve
from sklearn.inspection import permutation_importance

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.train import build_models, load_data, split_data
from src.utils import regression_metrics, save_figure, setup_plot_style

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

FEATURE_LABELS: dict[str, str] = {
    "area_m2": "Diện tích (m²)",
    "district": "Quận / Huyện",
    "khep_kin": "Khép kín",
    "dieu_hoa": "Điều hòa",
    "nong_lanh": "Nóng lạnh",
    "gac_xep": "Gác xép",
    "noi_that": "Nội thất",
    "may_giat": "Máy giặt",
    "khong_chung_chu": "Không chung chủ",
    "gio_tu_do": "Giờ tự do",
    "thang_may": "Thang máy",
    "ban_cong": "Ban công",
}

def evaluate_on_test(
    models: dict[str, object],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fit each model on full X_train and evaluate once on X_test."""
    rows: list[dict[str, object]] = []
    fitted_models: dict[str, object] = {}

    for name, model in models.items():
        fitted = clone(model)
        fitted.fit(X_train, y_train)
        fitted_models[name] = fitted

        y_train_pred = fitted.predict(X_train)
        y_test_pred = fitted.predict(X_test)

        train_metrics = regression_metrics(y_train, y_train_pred)
        test_metrics = regression_metrics(y_test, y_test_pred)

        best_params = str(fitted.best_params_) if isinstance(fitted, GridSearchCV) else ""
        if best_params:
            logger.info("%s best params (full train): %s", name, best_params)

        rows.append({
            "model": name,
            "train_MAE": train_metrics["MAE"],
            "MAE": test_metrics["MAE"],
            "RMSE": test_metrics["RMSE"],
            "MAPE": test_metrics["MAPE"],
            "R2": test_metrics["R2"],
            "best_params": best_params,
        })

    results_df = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    return results_df, fitted_models

def run_ablation(
    results_full: pd.DataFrame,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Compare ML models with vs without the 10 amenity features."""
    models_no_am = {
        name: model
        for name, model in build_models(include_amenities=False).items()
        if not name.startswith("Baseline")
    }
    no_am_df, _ = evaluate_on_test(models_no_am, X_train, y_train, X_test, y_test)

    full_sub = results_full[["model", "MAE", "RMSE", "R2"]].rename(columns={"MAE": "MAE_full", "RMSE": "RMSE_full", "R2": "R2_full"})

    no_am_sub = no_am_df[["model", "MAE", "RMSE", "R2"]].rename(columns={"MAE": "MAE_no_amenities", "RMSE": "RMSE_no_amenities", "R2": "R2_no_amenities"})

    ablation_df = full_sub.merge(no_am_sub, on="model", how="inner")
    ablation_df["MAE_improvement"] = ablation_df["MAE_no_amenities"] - ablation_df["MAE_full"]
    ablation_df["R2_gain"] = ablation_df["R2_full"] - ablation_df["R2_no_amenities"]
        
    return ablation_df.sort_values("MAE_full").reset_index(drop=True)

def plot_learning_curve(
    estimator: object,
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    filename: str = "eval_01_learning_curve.png"
) -> Path:
    """Compute and plot 5-fold CV learning curve (Train vs Validation MAE)."""
    cv = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    train_sizes = np.linspace(0.1, 1.0, 8)

    sizes, train_scores, val_scores = learning_curve(
        clone(estimator), X_train, y_train, train_sizes=train_sizes, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1,
    )

    train_mae_mean = -train_scores.mean(axis=1)
    train_mae_std = train_scores.std(axis=1)
    val_mae_mean = -val_scores.mean(axis=1)
    val_mae_std = val_scores.std(axis=1)

    logger.info(
        "Learning curve (%s): n=%d -> train=%.3f, val=%.3f | n=%d -> train=%.3f, val=%.3f", model_name, sizes[0], train_mae_mean[0], val_mae_mean[0], sizes[-1], train_mae_mean[-1], val_mae_mean[-1],
    )

    setup_plot_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(sizes, train_mae_mean, "o-", label="Train MAE", linewidth=2)
    ax.fill_between(
        sizes,
        train_mae_mean - train_mae_std,
        train_mae_mean + train_mae_std,
        alpha=0.15,
    )

    ax.plot(sizes, val_mae_mean, "s-", label="Validation MAE (5-fold CV)", linewidth=2)
    ax.fill_between(
        sizes,
        val_mae_mean - val_mae_std,
        val_mae_mean + val_mae_std,
        alpha=0.15,
    )

    ax.set_title(f"Learning Curve - {model_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Số mẫu huấn luyện")
    ax.set_ylabel("MAE (triệu đồng/tháng)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    output_path = save_figure(fig, filename)
    plt.close(fig)
    logger.info("Learning curve saved to %s", output_path.name)
    return output_path

def analyze_top_errors(
    estimator: object,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    top_n: int = 20,
    filename: str = "top20_errors.csv",
) -> pd.DataFrame:
    """Save and summarize the top N test listings with largest absolute errors."""
    df_full = pd.read_csv(config.PROCESSED_DATA_FILE, encoding="utf-8-sig")
    test_meta = df_full.loc[
        X_test.index,
        ["district", "area_m2", "amenity_count", "title", "description"],
    ].copy()

    y_pred = estimator.predict(X_test)
    test_meta["price_million"] = y_test.to_numpy(dtype=float)
    test_meta["pred_price"] = y_pred
    test_meta["error"] = test_meta["pred_price"] - test_meta["price_million"]
    test_meta["abs_error"] = test_meta["error"].abs()

    for col in ("title", "description"):
        test_meta[col] = test_meta[col].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()

    top_errors = test_meta.sort_values("abs_error", ascending=False).head(top_n).reset_index(drop=True)

    output_path = config.TABLES_DIR / filename
    top_errors.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info("Top %d errors saved to %s", top_n, output_path.name)

    n_under = int((top_errors["error"] < 0).sum())
    n_over = int((top_errors["error"] > 0).sum())
    logger.info("Top %d error direction: %d under-predicted, %d over-predicted", top_n, n_under, n_over)

    preview = top_errors[["district", "area_m2", "amenity_count", "price_million", "pred_price", "error", "abs_error"]].copy()
    preview["title_short"] = top_errors["title"].str.slice(0, 40)
    logger.info("Top %d worst predictions:\n%s", top_n, preview.to_string(index=False))
    return top_errors

def plot_permutation_importance(
    estimator: object,
    model_name: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    filename: str = "eval_02_permutation_importance.png"
) -> pd.DataFrame:
    """Compute and plot permutation important"""
    result = permutation_importance(estimator, X_test, y_test, scoring="neg_mean_absolute_error", n_repeats=20, random_state=config.RANDOM_STATE, n_jobs=-1)

    imp_df = pd.DataFrame({
        "feature": X_test.columns,
        "label": [FEATURE_LABELS.get(col, col) for col in X_test.columns],
        "importance_mean": result.importances_mean,
        "importance_std":result.importances_std,
    }).sort_values("importance_mean", ascending=True).reset_index(drop=True)

    logger.info(
        "Permutation importance (%s, MAE increase in million VND):\n%s", model_name, 
        imp_df.sort_values("importance_mean", ascending=False)[["feature", "importance_mean", "importance_std"]].to_string(index=False),
    )

    setup_plot_style()
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(
        imp_df["label"],
        imp_df["importance_mean"],
        xerr=imp_df["importance_std"],
        color="#2b6cb0",
        alpha=0.85,
        capsize=3,
    )
    
    ax.axvline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_title(f"Permutation importance - {model_name} (Test set)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Mức tăng MAE khi xáo trộn đặc trưng (triệu đồng/tháng)")
    ax.set_ylabel("")
    ax.grid(True, axis="x", alpha=0.3)

    output_path = save_figure(fig, filename)
    plt.close(fig)
    logger.info("Permutation importance saved to %s", output_path.name)
    return imp_df

def plot_lasso_coefficients(
    lasso_fitted: object,
    filename: str = "eval_03_lasso_coefficients.png",
) -> pd.DataFrame:
    """Extract and plot Lasso coefficients for area/amenitites and top districts"""
    lasso_pipe = (
        lasso_fitted.best_estimator_
        if isinstance(lasso_fitted, GridSearchCV)
        else lasso_fitted
    )

    raw_names = lasso_pipe.named_steps["prep"].get_feature_names_out()
    coefs = lasso_pipe.named_steps["model"].coef_

    coef_df = pd.DataFrame({"raw_feature": raw_names, "coef": coefs})
    n_zero = int((coef_df["coef"] == 0).sum())
    logger.info("Lasso coefficients: %d/%d features shrunk to exact 0", n_zero, len(coef_df))

    core_mask = coef_df["raw_feature"].str.startswith(("num__", "bin__"))
    core_df = coef_df[core_mask].copy()
    core_df["key"] = core_df["raw_feature"].str.split("__", n=1).str[1]
    core_df["label"] = core_df["key"].map(lambda k: FEATURE_LABELS.get(k, k))
    core_df.loc[core_df["key"] == "area_m2", "label"] = "Diện tích (theo 1 std)"
    core_df = core_df.sort_values("coef", ascending=True)

    logger.info(
        "Lasso core feature coefficients (million VND):\n%s",
        core_df.sort_values("coef", ascending=False)[["key", "coef"]].to_string(index=False),
    )

    dist_df = coef_df[coef_df["raw_feature"].str.startswith("cat__district_")].copy()
    dist_df["label"] = dist_df["raw_feature"].str.replace("cat__district_", "", regex=False)
    dist_sorted = dist_df.sort_values("coef")
    dist_top = pd.concat([dist_sorted.head(6), dist_sorted.tail(6)]).drop_duplicates().sort_values("coef")

    setup_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    for ax, df_plot, title in [
        (ax1, core_df, "Diện tích & 10 tiện ích"),
        (ax2, dist_top, "Top quận/huyện tác động mạnh nhất"),
    ]:
        colors = ["#2b6cb0" if v >= 0 else "#c53030" for v in df_plot["coef"]]
        ax.barh(df_plot["label"], df_plot["coef"], color=colors, alpha=0.85)
        ax.axvline(0, color="gray", linestyle="--", linewidth=1)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Hệ số Lasso (triệu đồng/tháng)")
        ax.grid(True, axis="x", alpha=0.3)

    fig.suptitle("Hệ số mô hình Lasso (giữ cố định các biến khác)", fontsize=13, fontweight="bold")
    fig.tight_layout()

    output_path = save_figure(fig, filename)
    plt.close(fig)
    logger.info("Lasso coefficients figure saved to %s", output_path.name)
    return coef_df

def save_and_verify_best_model(
    estimator: object,
    model_name: str,
    X_test: pd.DataFrame,
    output_path: Path = config.BEST_MODEL_FILE
) -> Path:
    """Save the best fitted pipeline and verify reload predictions"""
    joblib.dump(estimator, output_path)
    size_kb = output_path.stat().st_size / 1024
    logger.info("Save best model (%s) to %s (%.1f KB)", model_name, output_path.name, size_kb)

    loaded = joblib.load(output_path)

    orig_preds = estimator.predict(X_test)
    loaded_preds = loaded.predict(X_test)
    max_diff = float(np.max(np.abs(orig_preds - loaded_preds)))

    if not np.allclose(orig_preds, loaded_preds):
        raise ValueError(f"Loaded model differs from original. Max diff = {max_diff:.6f}")

    logger.info("Reload check on X_test passed (max_diff=%.6f)", max_diff)

    base_amenities = {col: 0 for col in config.BINARY_FEATURES}
    samples = [
        {
            "area_m2": 25.0,
            "district": "Cầu Giấy",
            **base_amenities,
            "khep_kin": 1,
            "dieu_hoa": 1,
            "nong_lanh": 1,
            "noi_that": 1,
        },
        {
            "area_m2": 25.0,
            "district": "Cầu Giấy",
            **base_amenities,
            "khep_kin": 1,
            "dieu_hoa": 1,
            "nong_lanh": 1,
            "noi_that": 1,
            "thang_may": 1,
        },
        {
            "area_m2": 20.0,
            "district": "Sóc Sơn",  # unseen district in train -> tests handle_unknown="ignore"
            **base_amenities,
            "khep_kin": 1,
            "dieu_hoa": 1,
        },
    ]

    sample_df = pd.DataFrame(samples)[config.FEATURE_COLS]
    sample_preds = loaded.predict(sample_df)

    for row, pred in zip(samples, sample_preds):
        logger.info(
            "Sample prediction | %-10s | %4.1f m2 | thang_may=%d -> %.2f million VND/month",
            row["district"],
            row["area_m2"],
            row["thang_may"],
            pred,
        )

    return output_path


def main() -> None:
    config.ensure_dirs()
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    models = build_models()
    results_df, fitted_models = evaluate_on_test(models, X_train, y_train, X_test, y_test)

    results_df.to_csv(config.RESULTS_TABLE_FILE, index=False, encoding="utf-8-sig")
    logger.info("Test evaluation saved to %s", config.RESULTS_TABLE_FILE.name)
    display_cols = ["model", "train_MAE", "MAE", "RMSE", "MAPE", "R2"]
    logger.info("Test results:\n%s", results_df[display_cols].to_string(index=False))

    ablation_df = run_ablation(results_df, X_train, y_train, X_test, y_test)
    ablation_df.to_csv(config.ABLATION_TABLE_FILE, index=False, encoding="utf-8-sig")
    logger.info("Ablation results saved to %s", config.ABLATION_TABLE_FILE.name)
    logger.info("Ablation:\n%s", ablation_df.to_string(index=False))

    best_model_name = str(results_df.iloc[0]["model"])
    best_fitted = fitted_models[best_model_name]
    best_estimator = (
        best_fitted.best_estimator_
        if isinstance(best_fitted, GridSearchCV)
        else best_fitted
    )
    plot_learning_curve(best_estimator, best_model_name, X_train, y_train)
    
    analyze_top_errors(best_estimator, X_test, y_test)

    plot_permutation_importance(best_estimator, best_model_name, X_test, y_test)
    plot_lasso_coefficients(lasso_fitted=fitted_models["Lasso"])

    save_and_verify_best_model(best_estimator, best_model_name, X_test)


if __name__ == "__main__":
    main()