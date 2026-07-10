import pandas as pd

from src.feature_engineering import add_engineered_features, rating_to_satisfaction
from src.preprocessing import clean_text, preprocess_dataframe
from src.config import MODEL_INPUT_COLUMNS, RATING_COLUMN


def test_rating_boundaries():
    assert rating_to_satisfaction(1) == "low"
    assert rating_to_satisfaction(4) == "low"
    assert rating_to_satisfaction(5) == "medium"
    assert rating_to_satisfaction(7) == "medium"
    assert rating_to_satisfaction(8) == "high"
    assert rating_to_satisfaction(10) == "high"


def test_text_cleaning_decodes_html():
    assert clean_text("I&#039;m <b>well</b>!") == "i'm well"


def test_rating_is_not_a_model_feature():
    assert RATING_COLUMN not in MODEL_INPUT_COLUMNS


def test_preparation_creates_three_class_target():
    raw = pd.DataFrame({
        "review": ["bad", "okay", "excellent"],
        "rating": [2, 6, 10],
        "drugName": ["a", "b", "c"],
        "condition": ["x", "y", "z"],
        "usefulCount": [0, 1, 2],
        "date": ["1-Jan-20", "2-Jan-20", "3-Jan-20"],
    })
    prepared = add_engineered_features(preprocess_dataframe(raw))
    assert prepared["satisfaction"].tolist() == ["low", "medium", "high"]
