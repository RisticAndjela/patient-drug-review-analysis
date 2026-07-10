# Patient Drug Review Satisfaction Classification

**Author:** Andjela Ristic, SV67/2022

This project predicts patient satisfaction from Drugs.com medication reviews as `low`, `medium`, or `high`. The final runtime is intentionally narrow: one supervised classification task, one production classifier, and Macro F1 as the primary metric.

## Final documentation

- Final project summary: [docs/final_drug_review_report_human.txt](/C:/Users/panonit/Documents/masinsko/patient-drug-review-analysis/docs/final_drug_review_report_human.txt)
- Historical model-comparison notes: [docs/experiment_results.md](/C:/Users/panonit/Documents/masinsko/patient-drug-review-analysis/docs/experiment_results.md)

The `.txt` summary is a repository-safe manual writeup of the final scope and pipeline. Files under `results/` always reflect the most recent local run, so they may differ if the project was last executed with `--sample-size` or `--text-only`. Historical experiment comparisons remain in documentation only and are not regenerated as runtime charts or reports.

## Problem definition

The target is derived from the original numeric `rating` column:

| Original rating | Satisfaction class |
|---|---|
| 1-4 | low |
| 5-7 | medium |
| 8-10 | high |

The original `rating` is used only to create `satisfaction`. It is never passed into the classifier, which prevents target leakage.

## Final runtime pipeline

`src.main` executes the complete final pipeline:

1. Load a Drugs.com CSV or TSV file.
2. Clean review text conservatively.
3. Normalize metadata and drop unusable rows.
4. Create engineered numeric features and the three-class target.
5. Train one Linear SVM model.
6. Save metrics, reports, plots, and the serialized model.

### Inputs used by the classifier

- review text: `review`
- categorical metadata: `drugName`, `condition`
- numeric metadata: `usefulCount`, `review_length`, `word_count`, `review_year`, `review_month`

### Preprocessing and feature engineering

- HTML entities and tags are removed.
- Text is lowercased and URLs are removed.
- Apostrophes are preserved to keep negations and contractions informative.
- Non-alphanumeric punctuation is stripped.
- Missing `drugName` and `condition` values become `unknown`.
- `usefulCount` is coerced to a non-negative numeric value.
- Invalid ratings, empty reviews, and exact duplicates are removed.
- `review_length`, `word_count`, `review_year`, and `review_month` are engineered before modeling.

### Final feature representation

The classifier uses:

```python
TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.95,
    sublinear_tf=True,
    stop_words=None,
    max_features=50_000,
)
```

When metadata is enabled, the pipeline also applies:

- `OneHotEncoder(handle_unknown="ignore", min_frequency=2)` to `drugName` and `condition`
- `SimpleImputer(strategy="median")` and `MaxAbsScaler()` to numeric features

### Final classifier

```python
LinearSVC(
    C=0.5,
    class_weight="balanced",
    random_state=42,
)
```

`--text-only` keeps the same Linear SVM but removes categorical and numeric metadata from the feature pipeline.

## Dataset and split behavior

Dataset source: `jessicali9530/kuc-hackathon-winter-2018`

Expected raw columns:

- `uniqueID`
- `drugName`
- `condition`
- `review`
- `rating`
- `date`
- `usefulCount`

The repository includes `data/drugsComTest_raw.csv` for local execution.

Runtime split behavior:

- with `--train` only: internal stratified 80/20 split
- with `--train` and `--test`: use separate official files
- with `--sample-size N`: subsample the training portion only, still stratified

## Evaluation

Because the dataset is imbalanced, Macro F1 is the primary metric. Final evaluation includes:

- precision, recall, and F1-score for `low`, `medium`, and `high`
- macro precision
- macro recall
- Macro F1
- Weighted F1 as a secondary descriptive metric
- confusion matrix
- class support

Accuracy is intentionally not calculated, saved, or used for model selection.

The main remaining weakness is the `medium` class, which is harder to separate from the two extremes because many 5-7 reviews contain mixed sentiment.

## Final scope

The final submitted application is the classification path driven by [`src/main.py`](/C:/Users/panonit/Documents/masinsko/patient-drug-review-analysis/src/main.py).

## Setup

Run from the project root in Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Execution

Quick sample run:

```powershell
python -m src.main --train data\drugsComTest_raw.csv --sample-size 10000
```

Run on all rows in a single file with an internal stratified 80/20 split:

```powershell
python -m src.main --train data\drugsComTest_raw.csv
```

Run with the official train/test files:

```powershell
python -m src.main --train data\drugsComTrain_raw.tsv --test data\drugsComTest_raw.tsv
```

Run the text-only variant without metadata:

```powershell
python -m src.main --train data\drugsComTest_raw.csv --text-only
```

## Outputs

Each run writes:

- `results/final_metrics.csv`
- `results/run_summary.json`
- `results/models/linear_svm.joblib`
- `results/reports/linear_svm_classification_report.txt`
- `results/reports/linear_svm_classification_report.csv`
- `results/reports/linear_svm_confusion_matrix.csv`
- `results/plots/linear_svm_confusion_matrix.png`
- `results/plots/rating_distribution.csv`
- `results/plots/rating_distribution.png`
- `results/plots/satisfaction_distribution.csv`
- `results/plots/satisfaction_distribution.png`
- `results/plots/top_conditions.csv`
- `results/plots/top_drugs.csv`
- `results/plots/numeric_summary.csv`
- `results/plots/missing_values.csv`

## Warning

This model analyzes user-reported experience from online reviews. It is not medical advice and must not be used to diagnose, prescribe, or replace professional clinical judgment.
