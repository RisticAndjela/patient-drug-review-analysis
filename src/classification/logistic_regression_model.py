from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from classification.pipeline import build_preprocessor
from config import RANDOM_STATE


def build_logistic_regression_model() -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(use_char_features=True)),
            (
                "model",
                LogisticRegression(
                    C=4.0,
                    max_iter=3000,
                    solver="saga",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
