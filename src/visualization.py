from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

matplotlib.use("Agg")


def save_basic_eda_tables(
    # full dataframe
    df: pd.DataFrame,
    # rating column
    rating_column: str,
    # class label column
    label_column: str,
    # class order
    class_names: list[str],
    # output folder
    output_dir: Path,
) -> None:
    # saves the basic eda tables
    output_dir.mkdir(parents=True, exist_ok=True)
    # choose this because these tables are easy to reuse in the report
    df[rating_column].value_counts().sort_index().rename("count").to_csv(output_dir / "rating_distribution.csv")
    df[label_column].value_counts().reindex(class_names, fill_value=0).rename("count").to_csv(
        output_dir / "satisfaction_distribution.csv"
    )
    df["condition"].value_counts().head(30).rename("count").to_csv(output_dir / "top_conditions.csv")
    df["drugName"].value_counts().head(30).rename("count").to_csv(output_dir / "top_drugs.csv")
    df[["review_length", "word_count", "usefulCount", "rating"]].describe().to_csv(output_dir / "numeric_summary.csv")
    pd.DataFrame(
        {
            "column": df.columns,
            "missing_count": [df[column].isna().sum() for column in df.columns],
            "missing_percent": [df[column].isna().mean() * 100 for column in df.columns],
        }
    ).to_csv(output_dir / "missing_values.csv", index=False)


def _save_bar(counts: pd.Series, title: str, xlabel: str, filename: str, output_dir: Path) -> None:
    # draws a simple bar chart
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.bar(counts.index.astype(str), counts.values)
    axis.set_xlabel(xlabel)
    axis.set_ylabel("Number of reviews")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(output_dir / filename, dpi=160)
    plt.close(figure)


def plot_eda_distributions(
    # full dataframe
    df: pd.DataFrame,
    # rating column
    rating_column: str,
    # class label column
    label_column: str,
    # class order
    class_names: list[str],
    # output folder for images
    output_dir: Path,
) -> None:
    # draws the rating and class distributions
    _save_bar(df[rating_column].value_counts().sort_index(), "Distribution of ratings", "Rating", "rating_distribution.png", output_dir)
    satisfaction = df[label_column].value_counts().reindex(class_names, fill_value=0)
    _save_bar(satisfaction, "Distribution of satisfaction classes", "Satisfaction class", "satisfaction_distribution.png", output_dir)


def plot_confusion_matrix(matrix, model_name: str, class_names: list[str], output_dir: Path) -> None:
    # draws the confusion matrix for the final model
    output_dir.mkdir(parents=True, exist_ok=True)
    # suggested by ai to keep this as a helper so main stays cleaner
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=class_names)
    display.plot(cmap="Blues", values_format="d")
    display.ax_.set_title(f"{model_name} confusion matrix")
    display.figure_.tight_layout()
    safe_name = model_name.lower().replace(" ", "_")
    display.figure_.savefig(output_dir / f"{safe_name}_confusion_matrix.png", dpi=160)
    plt.close(display.figure_)
