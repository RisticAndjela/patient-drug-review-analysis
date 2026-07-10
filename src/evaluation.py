from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def _build_classification_report_frame(y_true, predictions, class_names: list[str]) -> pd.DataFrame:
    # builds a metrics table for each class
    precision, recall, f1_score, support = precision_recall_fscore_support(
        y_true,
        predictions,
        labels=class_names,
        # suggested by ai so this does not fail if one class is never predicted
        zero_division=0,
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        predictions,
        average="macro",
        labels=class_names,
        zero_division=0,
    )
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        y_true,
        predictions,
        average="weighted",
        labels=class_names,
        zero_division=0,
    )
    total_support = int(sum(support))

    rows = [
        {
            "label": label,
            "precision": float(label_precision),
            "recall": float(label_recall),
            "f1_score": float(label_f1_score),
            "support": int(label_support),
        }
        for label, label_precision, label_recall, label_f1_score, label_support in zip(
            class_names, precision, recall, f1_score, support
        )
    ]
    rows.extend(
        [
            {
                "label": "macro avg",
                "precision": float(macro_precision),
                "recall": float(macro_recall),
                "f1_score": float(macro_f1),
                "support": total_support,
            },
            {
                "label": "weighted avg",
                "precision": float(weighted_precision),
                "recall": float(weighted_recall),
                "f1_score": float(weighted_f1),
                "support": total_support,
            },
        ]
    )
    return pd.DataFrame(rows)


def _format_classification_report(report_df: pd.DataFrame) -> str:
    # turns the table into text for easier reading
    display = report_df.copy()
    for column in ("precision", "recall", "f1_score"):
        display[column] = display[column].map(lambda value: f"{value:.4f}")
    display["support"] = display["support"].astype(int)
    return display.rename(columns={"f1_score": "f1-score"}).to_string(index=False)


def evaluate_classifier(model, X_test, y_test, model_name: str, class_names: list[str]) -> dict:
    # calculates the main metrics for the model
    predictions = model.predict(X_test)
    report_df = _build_classification_report_frame(y_test, predictions, class_names)
    report_by_label = report_df.set_index("label")
    return {
        "model": model_name,
        # choose this because macro f1 matters more when classes are imbalanced
        "precision_macro": float(report_by_label.loc["macro avg", "precision"]),
        "recall_macro": float(report_by_label.loc["macro avg", "recall"]),
        "f1_macro": float(report_by_label.loc["macro avg", "f1_score"]),
        "f1_weighted": float(report_by_label.loc["weighted avg", "f1_score"]),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=class_names),
        "classification_report_df": report_df,
        "classification_report_text": _format_classification_report(report_df),
    }


def save_detailed_results(metrics: dict, class_names: list[str], output_dir: Path) -> None:
    # saves the report and confusion matrix to files
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_name = metrics["model"].lower().replace(" ", "_")
    (output_dir / f"{safe_name}_classification_report.txt").write_text(
        metrics["classification_report_text"], encoding="utf-8"
    )
    metrics["classification_report_df"].to_csv(output_dir / f"{safe_name}_classification_report.csv", index=False)
    pd.DataFrame(metrics["confusion_matrix"], index=class_names, columns=class_names).to_csv(
        output_dir / f"{safe_name}_confusion_matrix.csv"
    )


def final_metrics_to_dataframe(metrics: dict, class_names: list[str]) -> pd.DataFrame:
    # builds one final row for the csv output
    report_by_label = metrics["classification_report_df"].set_index("label")
    row = {
        "model": metrics["model"],
        "primary_metric": "f1_macro",
        "macro_precision": metrics["precision_macro"],
        "macro_recall": metrics["recall_macro"],
        "macro_f1": metrics["f1_macro"],
        "weighted_f1": metrics["f1_weighted"],
    }
    for label in class_names:
        row[f"{label}_precision"] = float(report_by_label.loc[label, "precision"])
        row[f"{label}_recall"] = float(report_by_label.loc[label, "recall"])
        row[f"{label}_f1"] = float(report_by_label.loc[label, "f1_score"])
        row[f"{label}_support"] = int(report_by_label.loc[label, "support"])
    return pd.DataFrame([row])
