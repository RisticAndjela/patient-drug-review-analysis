from pathlib import Path
import pandas as pd

try:
    from ..config import PLOTS_DIR
except ImportError:
    from config import PLOTS_DIR


def save_basic_eda_tables(df: pd.DataFrame, output_dir: Path = PLOTS_DIR) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    df["rating"].value_counts().sort_index().rename("count").to_csv(output_dir / "rating_distribution.csv")
    df["satisfaction"].value_counts().reindex(["low", "medium", "high"], fill_value=0).rename("count").to_csv(
        output_dir / "satisfaction_distribution.csv"
    )
    df["condition"].value_counts().head(30).rename("count").to_csv(output_dir / "top_conditions.csv")
    df["drugName"].value_counts().head(30).rename("count").to_csv(output_dir / "top_drugs.csv")
    df[["review_length", "word_count", "usefulCount", "rating"]].describe().to_csv(
        output_dir / "numeric_summary.csv"
    )
    pd.DataFrame(
        {
            "column": df.columns,
            "missing_count": [df[column].isna().sum() for column in df.columns],
            "missing_percent": [df[column].isna().mean() * 100 for column in df.columns],
        }
    ).to_csv(output_dir / "missing_values.csv", index=False)
