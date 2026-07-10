from pathlib import Path
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

try:
    from ..config import CLASS_NAMES
except ImportError:
    from config import CLASS_NAMES


def evaluate_classifier(model, X_test, y_test, model_name: str) -> dict:
    predictions = model.predict(X_test)
    report_dict = classification_report(
        y_test,
        predictions,
        labels=CLASS_NAMES,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    return {
        "model": model_name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision_macro": precision_score(y_test, predictions, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, predictions, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, predictions, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_test, predictions, average="weighted", zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=CLASS_NAMES),
        "classification_report_dict": report_dict,
        "classification_report_text": classification_report(
            y_test,
            predictions,
            labels=CLASS_NAMES,
            target_names=CLASS_NAMES,
            digits=4,
            zero_division=0,
        ),
    }


def save_detailed_results(metrics: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_name = metrics["model"].lower().replace(" ", "_")
    (output_dir / f"{safe_name}_classification_report.txt").write_text(
        metrics["classification_report_text"], encoding="utf-8"
    )
    pd.DataFrame(metrics["classification_report_dict"]).transpose().to_csv(
        output_dir / f"{safe_name}_classification_report.csv"
    )
    pd.DataFrame(
        metrics["confusion_matrix"], index=CLASS_NAMES, columns=CLASS_NAMES
    ).to_csv(output_dir / f"{safe_name}_confusion_matrix.csv")


def metrics_to_dataframe(metrics_list: list[dict]) -> pd.DataFrame:
    columns = [
        "model",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
    ]
    return (
        pd.DataFrame([{column: item[column] for column in columns} for item in metrics_list])
        .sort_values("f1_macro", ascending=False)
        .reset_index(drop=True)
    )
