from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, OneHotEncoder

try:
    from ..config import (
        TEXT_COLUMN,
        CATEGORICAL_COLUMNS,
        NUMERIC_COLUMNS,
        MAX_FEATURES_WORD,
    )
except ImportError:
    from config import TEXT_COLUMN, CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, MAX_FEATURES_WORD


def build_preprocessor(include_metadata: bool = True) -> ColumnTransformer:
    """Build sparse, leakage-safe features for all classifiers."""
    transformers = [
        (
            "word_tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=MAX_FEATURES_WORD,
                min_df=2,
                max_df=0.98,
                sublinear_tf=True,
                strip_accents="unicode",
                stop_words="english",
            ),
            TEXT_COLUMN,
        )
    ]

    if include_metadata:
        transformers.extend(
            [
                (
                    "categorical",
                    OneHotEncoder(handle_unknown="ignore", min_frequency=2),
                    CATEGORICAL_COLUMNS,
                ),
                (
                    "numeric",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", MaxAbsScaler()),
                        ]
                    ),
                    NUMERIC_COLUMNS,
                ),
            ]
        )

    return ColumnTransformer(transformers=transformers)
