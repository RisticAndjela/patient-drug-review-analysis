import argparse
import html
import json
import re
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

if __package__ in (None, ""):
    from classification import build_svm_model
    from evaluation import evaluate_classifier, final_metrics_to_dataframe, save_detailed_results
    from visualization import plot_confusion_matrix, plot_eda_distributions, save_basic_eda_tables
else:
    from .classification import build_svm_model
    from .evaluation import evaluate_classifier, final_metrics_to_dataframe, save_detailed_results
    from .visualization import plot_confusion_matrix, plot_eda_distributions, save_basic_eda_tables

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RANDOM_STATE = 42
TEST_SIZE = 0.20

TEXT_COLUMN = "review"
RATING_COLUMN = "rating"
LABEL_COLUMN = "satisfaction"

CLASS_NAMES = ["low", "medium", "high"]
LOW_MAX_RATING = 4
MEDIUM_MAX_RATING = 7

CATEGORICAL_COLUMNS = ["drugName", "condition"]
NUMERIC_COLUMNS = ["usefulCount", "review_length", "word_count", "review_year", "review_month"]
MODEL_INPUT_COLUMNS = [TEXT_COLUMN, *CATEGORICAL_COLUMNS, *NUMERIC_COLUMNS]

MAX_FEATURES_WORD = 50_000
REQUIRED_COLUMNS = {TEXT_COLUMN, RATING_COLUMN}

RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
REPORTS_DIR = RESULTS_DIR / "reports"
MODELS_DIR = RESULTS_DIR / "models"

for directory in (RESULTS_DIR, PLOTS_DIR, REPORTS_DIR, MODELS_DIR):
    directory.mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    # reads command line arguments
    parser = argparse.ArgumentParser(description="Three-class patient satisfaction classification from drug reviews")
    parser.add_argument("--train", required=True, help="Path to a Drugs.com CSV or TSV file")
    parser.add_argument("--test", help="Optional official test CSV/TSV. Without it, a stratified 80/20 split is used")
    # for quick runs on a smaller dataset
    parser.add_argument("--sample-size", type=int, default=0, help="Maximum training rows; 0 uses all rows")
    # uses only text without extra columns
    parser.add_argument("--text-only", action="store_true", help="Use only TF-IDF review text and exclude metadata")
    return parser.parse_args()


def load_data(path: str | Path) -> pd.DataFrame:
    # loads a csv or tsv file
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file was not found: {path.resolve()}")

    separator = "\t" if path.suffix.lower() == ".tsv" else ","
    data = pd.read_csv(path, sep=separator)

    missing = REQUIRED_COLUMNS.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return data


def load_train_test(train_path: str | Path, test_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    # loads both files in the same way
    return load_data(train_path), load_data(test_path)


def clean_text(value: object) -> str:
    # cleans one text before the tf idf step
    if pd.isna(value):
        return ""

    text = html.unescape(str(value)).lower()
    # suggested by ai to remove html and links before other cleaning
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # choose this because apostrophes can keep sentence meaning clearer
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    # cleans and normalizes the whole dataframe
    data = df.copy()
    data[TEXT_COLUMN] = data[TEXT_COLUMN].map(clean_text)
    data[RATING_COLUMN] = pd.to_numeric(data[RATING_COLUMN], errors="coerce")

    for column in CATEGORICAL_COLUMNS:
        if column not in data:
            data[column] = "unknown"
        data[column] = data[column].fillna("unknown").astype(str).str.lower().str.strip().replace("", "unknown")

    if "usefulCount" not in data:
        data["usefulCount"] = 0
    data["usefulCount"] = pd.to_numeric(data["usefulCount"], errors="coerce").fillna(0).clip(lower=0)

    data = data.dropna(subset=[RATING_COLUMN])
    data = data[data[RATING_COLUMN].between(1, 10)]
    data = data[data[TEXT_COLUMN].str.len() > 0]

    duplicate_subset = [column for column in ("drugName", "condition", "review", "rating") if column in data]
    data = data.drop_duplicates(subset=duplicate_subset).reset_index(drop=True)
    return data


def rating_to_satisfaction(rating: float) -> str:
    # maps the numeric rating to low medium high
    if rating <= LOW_MAX_RATING:
        return "low"
    if rating <= MEDIUM_MAX_RATING:
        return "medium"
    return "high"


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    # adds the target and helper numeric columns
    data = df.copy()
    data["review_length"] = data[TEXT_COLUMN].str.len().astype(float)
    data["word_count"] = data[TEXT_COLUMN].str.split().str.len().astype(float)

    if "date" in data:
        # had this problem and ai suggested mixed format because dates were inconsistent
        dates = pd.to_datetime(data["date"], format="mixed", errors="coerce")
        data["review_year"] = dates.dt.year.astype(float)
        data["review_month"] = dates.dt.month.astype(float)
    else:
        data["review_year"] = np.nan
        data["review_month"] = np.nan

    data[LABEL_COLUMN] = data[RATING_COLUMN].map(rating_to_satisfaction)
    return data


def prepare_frame(raw: pd.DataFrame) -> pd.DataFrame:
    # combines cleaning and feature engineering
    data = add_engineered_features(preprocess_dataframe(raw))
    missing = [column for column in MODEL_INPUT_COLUMNS if column not in data]
    if missing:
        raise ValueError(f"Prepared data is missing model columns: {missing}")
    return data


def sample_training_data(data: pd.DataFrame, sample_size: int) -> pd.DataFrame:
    # takes a smaller sample if requested
    if sample_size <= 0 or len(data) <= sample_size:
        return data.reset_index(drop=True)
    # keeps class balance even on a smaller sample
    # choose this because a random sample can hurt class balance
    sampled, _ = train_test_split(
        data,
        train_size=sample_size,
        stratify=data[LABEL_COLUMN],
        random_state=RANDOM_STATE,
    )
    return sampled.reset_index(drop=True)


def make_train_test(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    # builds the train and test split
    if args.test:
        # uses separate train and test files if provided
        raw_train, raw_test = load_train_test(args.train, args.test)
        train_data = sample_training_data(prepare_frame(raw_train), args.sample_size)
        test_data = prepare_frame(raw_test).reset_index(drop=True)
        return train_data, test_data

    # otherwise makes a stratified split from one file
    # suggested by ai to split after preparation so stratify uses final labels
    all_data = prepare_frame(load_data(args.train))
    train_data, test_data = train_test_split(
        all_data,
        test_size=TEST_SIZE,
        stratify=all_data[LABEL_COLUMN],
        random_state=RANDOM_STATE,
    )
    train_data = sample_training_data(train_data, args.sample_size)
    return train_data, test_data.reset_index(drop=True)


def main() -> None:
    # main function for the whole pipeline
    args = parse_args()
    train_data, test_data = make_train_test(args)

    # runs eda on the full prepared dataset
    combined_for_eda = pd.concat([train_data, test_data], ignore_index=True)
    save_basic_eda_tables(combined_for_eda, RATING_COLUMN, LABEL_COLUMN, CLASS_NAMES, PLOTS_DIR)
    plot_eda_distributions(combined_for_eda, RATING_COLUMN, LABEL_COLUMN, CLASS_NAMES, PLOTS_DIR)

    # only the allowed model columns go into training
    X_train = train_data[MODEL_INPUT_COLUMNS]
    y_train = train_data[LABEL_COLUMN]
    X_test = test_data[MODEL_INPUT_COLUMNS]
    y_test = test_data[LABEL_COLUMN]

    print(f"Training rows: {len(train_data):,}")
    print(f"Test rows: {len(test_data):,}")
    print("Training class distribution:")
    print(y_train.value_counts().to_string())

    # keeps the same model name in output files
    model_name = "Linear SVM"
    model = build_svm_model(
        # text column
        TEXT_COLUMN,
        # categorical columns
        CATEGORICAL_COLUMNS,
        # numeric columns
        NUMERIC_COLUMNS,
        # limit for tf idf feature count
        MAX_FEATURES_WORD,
        # seed for reproducible results
        RANDOM_STATE,
        # skips metadata when text only is enabled
        # choose this because the model stays the same and only the input changes
        include_metadata=not args.text_only,
    )

    print(f"\nTraining {model_name}...")
    model.fit(X_train, y_train)
    metrics = evaluate_classifier(model, X_test, y_test, model_name, CLASS_NAMES)
    save_detailed_results(metrics, CLASS_NAMES, REPORTS_DIR)
    plot_confusion_matrix(metrics["confusion_matrix"], model_name, CLASS_NAMES, PLOTS_DIR)
    joblib.dump(model, MODELS_DIR / "linear_svm.joblib")

    final_metrics = final_metrics_to_dataframe(metrics, CLASS_NAMES)
    final_metrics.to_csv(RESULTS_DIR / "final_metrics.csv", index=False)

    summary = {
        "model": model_name,
        "primary_metric": "f1_macro",
        "macro_f1": float(metrics["f1_macro"]),
        "macro_precision": float(metrics["precision_macro"]),
        "macro_recall": float(metrics["recall_macro"]),
        "weighted_f1": float(metrics["f1_weighted"]),
        "training_rows": len(train_data),
        "test_rows": len(test_data),
        "metadata_included": not args.text_only,
        "rating_used_as_input": False,
    }
    (RESULTS_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nClassification report:")
    print(metrics["classification_report_text"])
    print("\nRun summary:")
    print(json.dumps(summary, indent=2))
    print(f"\nFinal Macro F1: {metrics['f1_macro']:.4f}")
    print(f"Results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
