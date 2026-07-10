import html
import re
import pandas as pd


def clean_text(value: object) -> str:
    """Apply conservative cleaning suitable for word-level TF-IDF."""
    if pd.isna(value):
        return ""

    text = html.unescape(str(value)).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # Keep apostrophes because contractions and negations carry sentiment.
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean rows, normalize metadata, and remove unusable observations."""
    data = df.copy()
    data["review"] = data["review"].map(clean_text)
    data["rating"] = pd.to_numeric(data["rating"], errors="coerce")

    for column in ("drugName", "condition"):
        if column not in data:
            data[column] = "unknown"
        data[column] = (
            data[column]
            .fillna("unknown")
            .astype(str)
            .str.lower()
            .str.strip()
            .replace("", "unknown")
        )

    if "usefulCount" not in data:
        data["usefulCount"] = 0
    data["usefulCount"] = pd.to_numeric(data["usefulCount"], errors="coerce").fillna(0).clip(lower=0)

    data = data.dropna(subset=["rating"])
    data = data[data["rating"].between(1, 10)]
    data = data[data["review"].str.len() > 0]

    # Exact duplicate reviews can otherwise appear in both train and test splits.
    duplicate_subset = [column for column in ("drugName", "condition", "review", "rating") if column in data]
    data = data.drop_duplicates(subset=duplicate_subset).reset_index(drop=True)
    return data
