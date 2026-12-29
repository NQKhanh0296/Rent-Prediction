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
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, KFold, learning_curve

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
    """"Compare ML models with vs without the 10 amenity features"""
    models_no_am = {
        name: model
        for name, model in build_models(include_amentities=False).items()
        if not name.startswith("Baseline")
    }
    no_am_df, _ = evaluate_on_test(models_no_am, X_train, y_train, X_test, y_test)

    full_sub = results_full[["model", "MAE", "RMSE", "R2"]].rename(columns={"MAE": "MAE_full", "RMSE": "RMSE_full", "R2": "R2_full"})

    no_am_sub = no_am_df[["model", "MAE", "RMSE", "R2"]].rename(columns={"MAE": "MAE_no_amenities", "RMSE": "RMSE_no_amenities", "R2": "R2_no_amenities"})

    ablation_df = full_sub.merge(no_am_sub, on="model", how="inner")
    ablation_df["MAE_improvement"] = ablation_df["MAE_no_amenities"] - ablation_df["MAE_full"]
    ablation_df["R2_gain"] = ablation_df["R2_full"] - ablation_df["R2_no_amenities"]
        
    return ablation_df.sort_values("MAE_full").reset_index(drop=True)
    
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
    

if __name__ == "__main__":
    main()