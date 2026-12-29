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

from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.utils.validation import check_is_fitted
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor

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

def build_preprocessor(include_amentities: bool = True) -> ColumnTransformer:
    """Build ColumnTransformer for numeric, categorical and optional binary features"""
    transformers=[
        ("num", StandardScaler(), config.NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), config.CATEGORICAL_FEATURES),
    ]
    if include_amentities:
        transformers.append(("bin", "passthrough", config.BINARY_FEATURES))

    return ColumnTransformer(transformers, remainder="drop")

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

def build_models(include_amentities: bool = True) -> dict[str, object]:
    """Build dict of baseline and regression models to compare"""
    inner_cv = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    ridge_pipe = Pipeline([
        ("prep", build_preprocessor(include_amentities)),
        ("model", Ridge()),
    ])
    ridge_search = GridSearchCV(
        ridge_pipe,
        param_grid={"model__alpha": [0.01, 0.1, 1.0, 10.0, 50.0, 100.0]},
        cv=inner_cv,
        scoring="neg_mean_absolute_error"
    )

    lasso_pipe = Pipeline([
        ("prep", build_preprocessor(include_amentities)),
        ("model", Lasso(max_iter=10_000, random_state=config.RANDOM_STATE)),
    ])
    lasso_search = GridSearchCV(
        lasso_pipe,
        param_grid={"model__alpha": [0.0001, 0.001, 0.005, 0.01, 0.05, 0.1, 1.0]},
        cv=inner_cv,
        scoring="neg_mean_absolute_error"
    )

    rf_pipe = Pipeline([
        ("prep", build_preprocessor(include_amentities)),
        ("model", RandomForestRegressor(random_state=config.RANDOM_STATE)),
    ])

    rf_search = GridSearchCV(
        rf_pipe,
        param_grid={
            "model__n_estimators": [100, 200],
            "model__max_depth": [6, 10, 15, None],
            "model__min_samples_leaf": [1, 2, 5],
        },
        cv=inner_cv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )

    svr_pipe = Pipeline([
        ("prep", build_preprocessor(include_amentities)),
        ("model", SVR(kernel="rbf")),
    ])

    svr_search = GridSearchCV(
        svr_pipe,
        param_grid={
            "model__C": [1.0, 10.0, 50.0],
            "model__gamma": ["scale", 0.01, 0.1],
            "model__epsilon": [0.05, 0.1, 0.2],
        },
        cv=inner_cv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )

    mlp_pipe = Pipeline([
        ("prep", build_preprocessor(include_amentities)),
        ("model", MLPRegressor(max_iter=500, early_stopping=True, n_iter_no_change=15, random_state=config.RANDOM_STATE)),
    ])

    mlp_search = GridSearchCV(
        mlp_pipe,
        param_grid={
            "model__hidden_layer_sizes": [(32, ), (64, ), (64, 32)],
            "model__alpha": [0.001, 0.01, 0.1, 1.0],
        },
        cv=inner_cv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )

    return {
        "Baseline (Global Median)": DummyRegressor(strategy="median"),
        "Baseline (District Median)": DistrictMedianRegressor(),
        "Linear Regression": Pipeline([
            ("prep", build_preprocessor(include_amentities)),
            ("model", LinearRegression()),
        ]),
        "Ridge": ridge_search,
        "Lasso": lasso_search,
        "Random Forest": rf_search,
        "SVR": svr_search,
        "MLPRegressor": mlp_search,
    }

def build_log_target_models() -> dict[str, object]:
    """Build log(price) variants of linear models to compare target transforms"""
    inner_cv = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    lr_log = TransformedTargetRegressor(
        regressor=Pipeline([
            ("prep", build_preprocessor()),
            ("model", LinearRegression()),
        ]),
        func=np.log,
        inverse_func=np.exp,
    )

    ridge_log_base = TransformedTargetRegressor(
        regressor=Pipeline([
            ("prep", build_preprocessor()),
            ("model", Ridge()),
        ]),
        func=np.log,
        inverse_func=np.exp,
    )
    
    ridge_log_search = GridSearchCV(
        ridge_log_base,
        param_grid={
            "regressor__model__alpha": [0.01, 0.1, 1.0, 10.0, 50.0, 100.0],
        },
        cv=inner_cv,
        scoring="neg_mean_absolute_error",
    )

    lasso_log_base = TransformedTargetRegressor(
        regressor=Pipeline([
            ("prep", build_preprocessor()),
            ("model", Lasso(max_iter=10_000, random_state=config.RANDOM_STATE)),
        ]),
        func=np.log,
        inverse_func=np.exp,
    )

    lasso_log_search = GridSearchCV(
        lasso_log_base,
        param_grid={"regressor__model__alpha": [0.0001, 0.001, 0.005, 0.01, 0.05, 0.1, 1.0]},
        cv=inner_cv,
        scoring="neg_mean_absolute_error"
    )

    return {
        "Linear Regression (log)": lr_log,
        "Ridge (log)": ridge_log_search,
        "Lasso (log)": lasso_log_search,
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
        best_params_list: list[dict[str, object]] = []
        for train_idx, val_idx in cv.split(X_train):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

            fitted = clone(model)
            fitted.fit(X_tr, y_tr)
            if isinstance(fitted, GridSearchCV):
                best_params_list.append(fitted.best_params_)
            y_pred = fitted.predict(X_val)
            fold_scores.append(regression_metrics(y_val, y_pred))
        
        if best_params_list:
            logger.info("%s best params per fold: %s", name, best_params_list)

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

    log_models = build_log_target_models()
    log_cv_results = cross_validate_models(log_models, X_train, y_train)

    linear_raw = cv_results[cv_results["model"].isin(["Linear Regression", "Ridge", "Lasso"])]
    target_compare = (
        pd.concat([linear_raw, log_cv_results], ignore_index=True)
        .sort_values("MAE_mean")
        .reset_index(drop=True)
    )

    log_output_path = config.TABLES_DIR / "log_target_cv.csv"
    target_compare.to_csv(log_output_path, index=False, encoding="utf-8-sig")

    logger.info("Raw vs log(price) CV save to %s", log_output_path.name)
    logger.info("Raw vs log(price) CV results:\n%s", target_compare.to_string(index=False))


if __name__ == "__main__":
    main()