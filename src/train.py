"""Train and compare regression models for Hanoi rental price prediction
Reads data/processed/rent_clean.csv, splits train/test, builds sklearn, Pipelines,
run 5-fold cross-validation and saves the comparison table to results/tables
"""
from __future__ import annotations

import logging
from pathlib import Path
import sys

import pandas as pd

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

def main() -> None:
    X, y = load_data()

    logger.info("Feature columns: %s", list(X.columns))
    logger.info("Missing values in X: %d, in y: %d", X.isna().sum().sum(), y.isna().sum())
    logger.info("Target summary: mean = %.2f, median = %.2f, min = %.2f, max = %.2f", y.mean(), y.median(), y.min(), y.max())

if __name__ == "__main__":
    main()