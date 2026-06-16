from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    TEXT_COLUMN,
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
    MAX_FEATURES_WORD,
    MAX_FEATURES_CHAR,
)


def build_preprocessor(use_char_features: bool = True) -> ColumnTransformer:
    """Build a shared preprocessing pipeline for classification models."""
    transformers = [
        (
            "word_tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=MAX_FEATURES_WORD,
                min_df=2,
                sublinear_tf=True,
                stop_words="english",
            ),
            TEXT_COLUMN,
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            CATEGORICAL_COLUMNS,
        ),
        (
            "numeric",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler(with_mean=False)),
                ]
            ),
            NUMERIC_COLUMNS,
        ),
    ]

    if use_char_features:
        transformers.append(
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=MAX_FEATURES_CHAR,
                    min_df=2,
                    sublinear_tf=True,
                ),
                TEXT_COLUMN,
            )
        )

    return ColumnTransformer(transformers=transformers)
