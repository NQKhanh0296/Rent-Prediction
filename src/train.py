"""Train and compare regression models for Hanoi rental price prediction
Reads data/processed/rent_clean.csv, splits train/test, builds sklearn, Pipelines,
run 5-fold cross-validation and saves the comparison table to results/tables
"""
from __future__ import annotations

import logging
from pathlib import Path
import sys

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, KFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.utils.validation import check_is_fitted
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.utils import regression_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt = "%H:%M:%S",
)

logger = logging.getLogger(__name__)

def load_data(path: Path = config.PROCESSED_DATA_FILE) -> tuple[pd.DataFrame, pd.Series]:
    """Load cleaned dataset and return the feature matrix X and target vector y"""
    df = pd.read_csv(path, encoding="utf-8-sig")

    X= df[config.FEATURE_COLS].copy()
    y = df[config.TARGET_COL].copy()
    logger.info("Loaded %s: X shape = %s, y length = %d", path.name, X.shape, len(y))
    return X, y

def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
    n_bins: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split X and y into train/test sets stratified by price quantities"""
    price_bins = pd.qcut(y, q=n_bins, labels=False, duplicates="drop")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=price_bins,
    )

    logger.info(
        "Split data: train = %s, test = %s (test_size=%.2f)",
        X_train.shape, X_test.shape, test_size,
    )

    logger.info(
        "Target train mean/median = %.3f / %.3f | test mean/median = %.3f / %.3f",
        y_train.mean(), y_train.median(), y_test.mean(), y_test.median(), 
    )

    unseen_in_train = sorted(set(X_test["district"]) - set(X_train["district"]))
    if unseen_in_train:
        logger.warning("Districts only in test, not in train %s", unseen_in_train)

    return X_train, X_test, y_train, y_test

def build_preprocessor():
    """Build ColumnTransformer for numeric, categorical and binary features"""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), config.NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), config.CATEGORICAL_FEATURES),
            ("bin", "passthrough", config.BINARY_FEATURES),
        ],
        remainder="drop",
    )

class DistrictMedianRegressor(RegressorMixin, BaseEstimator):
    """Baseline regressor that predicts the median price of each district"""
    def __init__(self, district_col: str = "district") -> None:
        self.district_col = district_col

    def fit(self, X: pd.DataFrame, y:pd.Series | np.ndarray) -> DistrictMedianRegressor:
        y_series = pd.Series(y).reset_index(drop=True)
        districts = X[self.district_col].reset_index(drop=True)
        self.global_median_: float = float(y_series.median())
        self.district_medians_: dict[str, float] = (y_series.groupby(districts).median().to_dict())
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self)
        preds = (X[self.district_col].map(self.district_medians_).fillna(self.global_median_))
        return preds.to_numpy(dtype=float)

def build_models() -> dict[str, object]:
    """Build dict of baseline and regression models to compare"""
    return {
        "Baseline (Global Median)": DummyRegressor(strategy="median"),
        "Baseline (District Median)": DistrictMedianRegressor(),
        "Linear Regression": Pipeline([
            ("prep", build_preprocessor()),
            ("model", LinearRegression()),
        ]),
    }

def cross_validate_models(
    models: dict[str, object],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = config.CV_FOLDS,
    random_state: int = config.RANDOM_STATE,
) -> pd.DataFrame:
    """Run K-Fold CV for each model and return mean/std metrics"""
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows: list[dict[str, object]] = []

    for name, model in models.items():
        fold_scores: list[dict[str, float]] = []
        for train_idx, val_idx in cv.split(X_train):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

            fitted = clone(model)
            fitted.fit(X_tr, y_tr)
            y_pred = fitted.predict(X_val)
            fold_scores.append(regression_metrics(y_val, y_pred))
        
        scores_df = pd.DataFrame(fold_scores)
        row: dict[str, object] = {"model": name}
        for metric in ("MAE", "RMSE", "MAPE", "R2"):
            row[f"{metric}_mean"] = float(scores_df[metric].mean())
            row[f"{metric}_std"] = float(scores_df[metric].std(ddof=0))
        rows.append(row)

    return pd.DataFrame(rows).sort_values("MAE_mean").reset_index(drop=True)
    
def main() -> None:
    config.ensure_dirs()

    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    models = build_models()
    cv_results = cross_validate_models(models, X_train, y_train)

    output_path = config.TABLES_DIR / "cv_results.csv"
    cv_results.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info("5-fold CV results saved to %s", output_path.name)
    logger.info("5-fold CV results:\n%s", cv_results.to_string(index=False))

if __name__ == "__main__":
    main()