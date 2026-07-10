import numpy as np
import pandas as pd

try:
    from .config import LOW_MAX_RATING, MEDIUM_MAX_RATING
except ImportError:
    from config import LOW_MAX_RATING, MEDIUM_MAX_RATING


def rating_to_satisfaction(rating: float) -> str:
    if rating <= LOW_MAX_RATING:
        return "low"
    if rating <= MEDIUM_MAX_RATING:
        return "medium"
    return "high"


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create the three-class target and leakage-safe metadata features."""
    data = df.copy()
    data["review_length"] = data["review"].str.len().astype(float)
    data["word_count"] = data["review"].str.split().str.len().astype(float)

    if "date" in data:
        dates = pd.to_datetime(data["date"], format="mixed", errors="coerce")
        data["review_year"] = dates.dt.year.astype(float)
        data["review_month"] = dates.dt.month.astype(float)
    else:
        data["review_year"] = np.nan
        data["review_month"] = np.nan

    data["satisfaction"] = data["rating"].map(rating_to_satisfaction)
    return data
