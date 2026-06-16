from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

from config import PLOTS_DIR


def plot_rating_distribution(df: pd.DataFrame, output_dir: Path = PLOTS_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)

    counts = df["rating"].value_counts().sort_index()
    plt.figure(figsize=(8, 5))
    plt.bar(counts.index.astype(str), counts.values)
    plt.xlabel("Rating")
    plt.ylabel("Number of reviews")
    plt.title("Distribution of drug ratings")
    plt.tight_layout()
    plt.savefig(output_dir / "rating_distribution.png", dpi=150)
    plt.close()


def plot_model_comparison(metrics_df: pd.DataFrame, output_dir: Path = PLOTS_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.bar(metrics_df["model"], metrics_df["f1"])
    plt.xlabel("Model")
    plt.ylabel("F1-score")
    plt.title("Classification model comparison")
    plt.tight_layout()
    plt.savefig(output_dir / "model_comparison_f1.png", dpi=150)
    plt.close()
