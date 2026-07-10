from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

try:
    from .pipeline import build_preprocessor
    from ..config import RANDOM_STATE
except ImportError:
    from classification.pipeline import build_preprocessor
    from config import RANDOM_STATE


def build_logistic_regression_model(include_metadata: bool = True) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(include_metadata)),
            (
                "model",
                LogisticRegression(
                    C=1.0,
                    class_weight="balanced",
                    max_iter=2000,
                    solver="saga",
                    random_state=RANDOM_STATE,
                )
            ),
        ]
    )
