import re
import html
import pandas as pd


def clean_text(value) -> str:
    """Basic review cleaning suitable for TF-IDF models."""
    if pd.isna(value):
        return ""

    text = str(value)
    text = html.unescape(text)
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean text and normalize missing values."""
    data = df.copy()

    if "review" not in data.columns:
        raise ValueError("Expected column 'review' was not found.")
    if "rating" not in data.columns:
        raise ValueError("Expected column 'rating' was not found.")

    data["review"] = data["review"].map(clean_text)

    for column in ["drugName", "condition"]:
        if column in data.columns:
            data[column] = data[column].fillna("unknown").astype(str).str.lower().str.strip()
        else:
            data[column] = "unknown"

    if "usefulCount" in data.columns:
        data["usefulCount"] = pd.to_numeric(data["usefulCount"], errors="coerce").fillna(0)
    else:
        data["usefulCount"] = 0

    data["rating"] = pd.to_numeric(data["rating"], errors="coerce")
    data = data.dropna(subset=["rating", "review"])

    return data
