"""Shared plotting helpers for EDA, evaluation, and clustering scripts."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import seaborn as sns
from numpy.typing import ArrayLike
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error)

# Allow running both as `python src/utils.py` and `python -m src.utils`.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def setup_plot_style() -> None:
    """Configure clean matplotlib/seaborn defaults with Vietnamese-safe font."""
    sns.set_theme(style="whitegrid", context="notebook")
    # Keep default DejaVu Sans so Vietnamese diacritics render on Linux and Windows.
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 110


def save_figure(
    fig: Figure,
    filename: str,
    output_dir: Path | None = None,
    dpi: int = 300,
) -> Path:
    """Save a matplotlib Figure cleanly into the project figures directory."""
    target_dir = config.FIGURES_DIR if output_dir is None else Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / filename
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    return output_path

def regression_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """Compute standard regression metrics, including MAE, RMSE, MAPE, R2"""
    return{
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        # MAPE is returned to %
        "MAPE": float(mean_absolute_percentage_error(y_true, y_pred) * 100.0),
        "R2": float(r2_score(y_true, y_pred)),
    }

if __name__ == "__main__":
    config.ensure_dirs()
    setup_plot_style()
    print(f"Plot style configured. Default figures directory: {config.FIGURES_DIR}")
