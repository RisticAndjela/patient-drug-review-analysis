from pathlib import Path
import pandas as pd

from config import PLOTS_DIR


def save_basic_eda_tables(df: pd.DataFrame, output_dir: Path = PLOTS_DIR):
    """Save simple EDA tables that can be used in the report."""
    output_dir.mkdir(parents=True, exist_ok=True)

    df["rating"].value_counts().sort_index().to_csv(output_dir / "rating_distribution.csv")
    df["condition"].value_counts().head(30).to_csv(output_dir / "top_conditions.csv")
    df["drugName"].value_counts().head(30).to_csv(output_dir / "top_drugs.csv")
    df[["review_length", "word_count", "usefulCount", "rating"]].describe().to_csv(
        output_dir / "numeric_summary.csv"
    )
