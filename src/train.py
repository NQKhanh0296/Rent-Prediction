"""Train and compare regression models for Hanoi rental price prediction
Reads data/processed/rent_clean.csv, splits train/test, builds sklearn, Pipelines,
run 5-fold cross-validation and saves the comparison table to results/tables
"""
from __future__ import annotations

import logging
from pathlib import Path
import sys

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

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
    


def main() -> None:
    X, y = load_data()

    logger.info("Feature columns: %s", list(X.columns))
    logger.info("Missing values in X: %d, in y: %d", X.isna().sum().sum(), y.isna().sum())
    logger.info("Target summary: mean = %.2f, median = %.2f, min = %.2f, max = %.2f", y.mean(), y.median(), y.min(), y.max())

    X_train, X_test, y_train, y_test = split_data(X, y)

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    logger.info("Transformed train set: %s", X_train_t.shape)

if __name__ == "__main__":
    main()