import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from config import (RANDOM_STATE, TEST_SIZE, LABEL_COLUMN, RATING_COLUMN, MODEL_INPUT_COLUMNS, MODELS_DIR, REPORTS_DIR, RESULTS_DIR)
    from data_loader import load_data, load_train_test
    from preprocessing import preprocess_dataframe
    from feature_engineering import add_engineered_features
    from classification.logistic_regression_model import build_logistic_regression_model
    from classification.naive_bayes_model import build_naive_bayes_model
    from classification.svm_model import build_svm_model
    from evaluation.classification_metrics import evaluate_classifier, metrics_to_dataframe, save_detailed_results
    from visualization.eda import save_basic_eda_tables
    from visualization.plots import plot_eda_distributions, plot_model_comparison, plot_confusion_matrix
else:
    from .config import (RANDOM_STATE, TEST_SIZE, LABEL_COLUMN, RATING_COLUMN, MODEL_INPUT_COLUMNS, MODELS_DIR, REPORTS_DIR, RESULTS_DIR)
    from .data_loader import load_data, load_train_test
    from .preprocessing import preprocess_dataframe
    from .feature_engineering import add_engineered_features
    from .classification.logistic_regression_model import build_logistic_regression_model
    from .classification.naive_bayes_model import build_naive_bayes_model
    from .classification.svm_model import build_svm_model
    from .evaluation.classification_metrics import evaluate_classifier, metrics_to_dataframe, save_detailed_results
    from .visualization.eda import save_basic_eda_tables
    from .visualization.plots import plot_eda_distributions, plot_model_comparison, plot_confusion_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Three-class patient satisfaction classification from drug reviews")
    parser.add_argument("--train", required=True, help="Path to a Drugs.com CSV or TSV file")
    parser.add_argument("--test", help="Optional official test CSV/TSV. Without it, a stratified 80/20 split is used")
    parser.add_argument("--sample-size", type=int, default=0, help="Maximum training rows; 0 uses all rows")
    parser.add_argument("--text-only", action="store_true", help="Use only TF-IDF review text and exclude metadata")
    parser.add_argument("--models", nargs="+", choices=["logistic", "naive_bayes", "svm"], default=["logistic", "naive_bayes", "svm"])
    return parser.parse_args()


def prepare_frame(raw: pd.DataFrame) -> pd.DataFrame:
    data = add_engineered_features(preprocess_dataframe(raw))
    missing = [column for column in MODEL_INPUT_COLUMNS if column not in data]
    if missing:
        raise ValueError(f"Prepared data is missing model columns: {missing}")
    return data


def sample_training_data(data: pd.DataFrame, sample_size: int) -> pd.DataFrame:
    if sample_size <= 0 or len(data) <= sample_size:
        return data
    sampled, _ = train_test_split(
        data,
        train_size=sample_size,
        stratify=data[LABEL_COLUMN],
        random_state=RANDOM_STATE,
    )
    return sampled.reset_index(drop=True)


def make_train_test(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    if args.test:
        raw_train, raw_test = load_train_test(args.train, args.test)
        train_data = sample_training_data(prepare_frame(raw_train), args.sample_size)
        test_data = prepare_frame(raw_test)
        return train_data, test_data

    all_data = sample_training_data(prepare_frame(load_data(args.train)), args.sample_size)
    train_data, test_data = train_test_split(
        all_data,
        test_size=TEST_SIZE,
        stratify=all_data[LABEL_COLUMN],
        random_state=RANDOM_STATE,
    )
    return train_data.reset_index(drop=True), test_data.reset_index(drop=True)


def build_models(include_metadata: bool, selected: list[str]):
    builders = {
        "logistic": ("Logistic Regression", build_logistic_regression_model),
        "naive_bayes": ("Naive Bayes", build_naive_bayes_model),
        "svm": ("Linear SVM", build_svm_model),
    }
    return {builders[key][0]: builders[key][1](include_metadata) for key in selected}


def main() -> None:
    args = parse_args()
    train_data, test_data = make_train_test(args)

    combined_for_eda = pd.concat([train_data, test_data], ignore_index=True)
    save_basic_eda_tables(combined_for_eda)
    plot_eda_distributions(combined_for_eda)

    # Explicit whitelist prevents rating, uniqueID, and raw date leakage.
    X_train = train_data[MODEL_INPUT_COLUMNS]
    y_train = train_data[LABEL_COLUMN]
    X_test = test_data[MODEL_INPUT_COLUMNS]
    y_test = test_data[LABEL_COLUMN]

    print(f"Training rows: {len(train_data):,}")
    print(f"Test rows: {len(test_data):,}")
    print("Training class distribution:")
    print(y_train.value_counts().to_string())

    metrics_list = []
    for model_name, model in build_models(not args.text_only, args.models).items():
        print(f"\nTraining {model_name}...")
        model.fit(X_train, y_train)
        metrics = evaluate_classifier(model, X_test, y_test, model_name)
        metrics_list.append(metrics)
        save_detailed_results(metrics, REPORTS_DIR)
        plot_confusion_matrix(metrics["confusion_matrix"], model_name)
        joblib.dump(model, MODELS_DIR / f"{model_name.lower().replace(' ', '_')}.joblib")
        print(metrics["classification_report_text"])

    comparison = metrics_to_dataframe(metrics_list)
    comparison.to_csv(RESULTS_DIR / "classification_metrics.csv", index=False)
    plot_model_comparison(comparison)

    best = comparison.iloc[0]
    summary = {
        "selection_metric": "f1_macro",
        "best_model": best["model"],
        "best_macro_f1": float(best["f1_macro"]),
        "training_rows": len(train_data),
        "test_rows": len(test_data),
        "metadata_included": not args.text_only,
        "rating_used_as_input": False,
    }
    (RESULTS_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nModel comparison:")
    print(comparison.to_string(index=False))
    print(f"\nSelected model: {best['model']} (Macro F1={best['f1_macro']:.4f})")
    print(f"Results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
