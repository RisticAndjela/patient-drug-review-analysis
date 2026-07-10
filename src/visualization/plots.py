from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

try:
    from ..config import PLOTS_DIR, CLASS_NAMES
except ImportError:
    from config import PLOTS_DIR, CLASS_NAMES


def _save_bar(counts: pd.Series, title: str, xlabel: str, filename: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.bar(counts.index.astype(str), counts.values)
    axis.set_xlabel(xlabel)
    axis.set_ylabel("Number of reviews")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(output_dir / filename, dpi=160)
    plt.close(figure)


def plot_eda_distributions(df: pd.DataFrame, output_dir: Path = PLOTS_DIR) -> None:
    _save_bar(df["rating"].value_counts().sort_index(), "Distribution of ratings", "Rating", "rating_distribution.png", output_dir)
    satisfaction = df["satisfaction"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    _save_bar(satisfaction, "Distribution of satisfaction classes", "Satisfaction class", "satisfaction_distribution.png", output_dir)


def plot_model_comparison(metrics_df: pd.DataFrame, output_dir: Path = PLOTS_DIR) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(metrics_df["model"], metrics_df["f1_macro"])
    axis.set_ylabel("Macro F1-score")
    axis.set_title("Classification model comparison")
    axis.set_ylim(0, 1)
    axis.tick_params(axis="x", rotation=10)
    figure.tight_layout()
    figure.savefig(output_dir / "model_comparison_macro_f1.png", dpi=160)
    plt.close(figure)


def plot_confusion_matrix(matrix, model_name: str, output_dir: Path = PLOTS_DIR) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=CLASS_NAMES)
    display.plot(cmap="Blues", values_format="d")
    display.ax_.set_title(f"{model_name} confusion matrix")
    display.figure_.tight_layout()
    safe_name = model_name.lower().replace(" ", "_")
    display.figure_.savefig(output_dir / f"{safe_name}_confusion_matrix.png", dpi=160)
    plt.close(display.figure_)
