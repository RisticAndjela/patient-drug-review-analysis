import argparse
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    RANDOM_STATE,
    TEST_SIZE,
    LABEL_COLUMN,
    MODELS_DIR,
    RESULTS_DIR,
)
from data_loader import load_train_test, load_data
from preprocessing import preprocess_dataframe
from feature_engineering import add_engineered_features

from classification.logistic_regression_model import build_logistic_regression_model
from classification.naive_bayes_model import build_naive_bayes_model
from classification.svm_model import build_svm_model

from clustering.features import build_clustering_features
from clustering.kmeans_model import find_best_kmeans
from clustering.gmm_model import find_best_gmm

from evaluation.classification_metrics import evaluate_classifier, metrics_to_dataframe
from evaluation.clustering_metrics import clustering_results_to_dataframe

from visualization.eda import save_basic_eda_tables
from visualization.plots import plot_rating_distribution, plot_model_comparison


def parse_args():
    parser = argparse.ArgumentParser(description="Drug review ML project")

    parser.add_argument("--train", required=True, help="Path to drugsComTrain_raw.tsv or CSV file")
    parser.add_argument("--test", default=None, help="Optional path to drugsComTest_raw.tsv or CSV file")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=50000,
        help="Optional sample size for faster experimentation. Use 0 for full dataset.",
    )
    parser.add_argument(
        "--skip-clustering",
        action="store_true",
        help="Skip KMeans/GMM clustering step.",
    )

    return parser.parse_args()


def prepare_data(train_path, test_path=None, sample_size=50000):
    if test_path:
        train_df, test_df = load_train_test(train_path, test_path)
        data = pd.concat([train_df, test_df], ignore_index=True)
    else:
        data = load_data(train_path)

    data = preprocess_dataframe(data)
    data = add_engineered_features(data)

    if sample_size and sample_size > 0 and len(data) > sample_size:
        data = data.sample(n=sample_size, random_state=RANDOM_STATE).reset_index(drop=True)

    return data


def run_classification(data):
    X = data.drop(columns=[LABEL_COLUMN])
    y = data[LABEL_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    models = {
        "Logistic Regression": build_logistic_regression_model(),
        "Naive Bayes": build_naive_bayes_model(),
        "SVM": build_svm_model(),
    }

    all_metrics = []

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)

        metrics = evaluate_classifier(model, X_test, y_test, name)
        all_metrics.append(metrics)

        joblib.dump(model, MODELS_DIR / f"{name.lower().replace(' ', '_')}.joblib")

        print(metrics["classification_report"])

    metrics_df = metrics_to_dataframe(all_metrics)
    metrics_df.to_csv(RESULTS_DIR / "classification_metrics.csv", index=False)
    plot_model_comparison(metrics_df)

    return metrics_df


def run_clustering(data):
    print("Building clustering features...")
    features, _ = build_clustering_features(data)

    print("Training K-Means...")
    best_kmeans, kmeans_results = find_best_kmeans(features)
    print(f"Best K-Means: k={best_kmeans['k']}, silhouette={best_kmeans['score']:.4f}")

    kmeans_df = clustering_results_to_dataframe(kmeans_results, "kmeans")
    kmeans_df.to_csv(RESULTS_DIR / "kmeans_results.csv", index=False)

    print("Training GMM...")
    best_gmm, gmm_results = find_best_gmm(features)
    print(
        "Best GMM: "
        f"components={best_gmm['components']}, "
        f"covariance={best_gmm['covariance_type']}, "
        f"silhouette={best_gmm['score']:.4f}"
    )

    gmm_df = clustering_results_to_dataframe(gmm_results, "gmm")
    gmm_df.to_csv(RESULTS_DIR / "gmm_results.csv", index=False)

    return kmeans_df, gmm_df


def main():
    args = parse_args()

    data = prepare_data(args.train, args.test, args.sample_size)

    save_basic_eda_tables(data)
    plot_rating_distribution(data)

    metrics_df = run_classification(data)
    print(metrics_df)

    if not args.skip_clustering:
        run_clustering(data)

    print(f"Results saved to: {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()
