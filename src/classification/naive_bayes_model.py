from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

try:
    from .pipeline import build_preprocessor
except ImportError:
    from classification.pipeline import build_preprocessor


def build_naive_bayes_model(include_metadata: bool = True) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(include_metadata)),
            ("model", MultinomialNB(alpha=0.5)),
        ]
    )
