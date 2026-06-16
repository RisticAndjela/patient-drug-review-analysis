from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from classification.pipeline import build_preprocessor


def build_naive_bayes_model() -> Pipeline:
    # MultinomialNB works well with TF-IDF and non-negative one-hot features.
    # Numeric features are standardized in the shared pipeline, so this model
    # uses only text/categorical features through a lighter preprocessor.
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(use_char_features=False)),
            ("model", MultinomialNB(alpha=0.5)),
        ]
    )
