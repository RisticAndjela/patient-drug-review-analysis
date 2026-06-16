import pandas as pd
from config import POSITIVE_THRESHOLD


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create simple numeric features from text and date columns."""
    data = df.copy()

    data["review_length"] = data["review"].str.len()
    data["word_count"] = data["review"].str.split().str.len().fillna(0)

    if "date" in data.columns:
        dates = pd.to_datetime(data["date"], errors="coerce")
        data["review_year"] = dates.dt.year
        data["review_month"] = dates.dt.month
    else:
        data["review_year"] = pd.NA
        data["review_month"] = pd.NA

    data["review_year"] = data["review_year"].fillna(data["review_year"].median())
    data["review_month"] = data["review_month"].fillna(data["review_month"].median())

    # Binary classification target:
    # 1 = positive patient experience, 0 = negative/neutral experience.
    data["sentiment"] = (data["rating"] >= POSITIVE_THRESHOLD).astype(int)

    return data
