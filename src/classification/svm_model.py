from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

try:
    from .pipeline import build_preprocessor
    from ..config import RANDOM_STATE
except ImportError:
    from classification.pipeline import build_preprocessor
    from config import RANDOM_STATE


def build_svm_model(include_metadata: bool = True) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(include_metadata)),
            (
                "model",
                LinearSVC(
                    C=5.0,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                )
            ),
        ]
    )
