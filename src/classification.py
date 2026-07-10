from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, OneHotEncoder
from sklearn.svm import LinearSVC


def build_preprocessor(
    # text column name
    text_column: str,
    # list of categorical columns
    categorical_columns: list[str],
    # list of numeric columns
    numeric_columns: list[str],
    # max number of tf idf features
    max_features_word: int,
    # whether metadata columns should be included
    include_metadata: bool = True,
) -> ColumnTransformer:
    # builds preprocessing for the model
    transformers = [
        (
            "word_tfidf",
            TfidfVectorizer(
                # treats upper and lower case the same
                lowercase=True,
                # uses both single words and short phrases
                # suggested by ai because bigrams can catch short review phrases
                ngram_range=(1, 2),
                # skips very rare words
                min_df=3,
                # removes words that appear almost everywhere
                max_df=0.95,
                # gives frequent words a softer effect
                # choose this because sublinear tf is often more stable for text
                sublinear_tf=True,
                stop_words=None,
                max_features=max_features_word,
            ),
            text_column,
        )
    ]

    if include_metadata:
        # choose this because metadata can improve results without changing the main model
        transformers.extend(
            [
                (
                    "categorical",
                    # suggested by ai so unknown values do not break prediction
                    OneHotEncoder(handle_unknown="ignore", min_frequency=2),
                    categorical_columns,
                ),
                (
                    "numeric",
                    Pipeline(
                        steps=[
                            # had this problem and ai suggested median to handle missing values
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", MaxAbsScaler()),
                        ]
                    ),
                    numeric_columns,
                ),
            ]
        )

    return ColumnTransformer(transformers=transformers)


def build_svm_model(
    # text column name
    text_column: str,
    # categorical columns
    categorical_columns: list[str],
    # numeric columns
    numeric_columns: list[str],
    # tf idf feature limit
    max_features_word: int,
    # random seed for the model
    random_state: int,
    # turns metadata on or off
    include_metadata: bool = True,
) -> Pipeline:
    # builds the final svm pipeline
    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(
                    text_column,
                    categorical_columns,
                    numeric_columns,
                    max_features_word,
                    include_metadata,
                ),
            ),
            (
                "model",
                LinearSVC(
                    # choose this because a smaller c is often steadier on sparse text
                    C=0.5,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )
