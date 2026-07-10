# Patient Drug Review Satisfaction Classification

**Author:** Andjela Ristic, SV67/2022

This project predicts patient satisfaction from Drugs.com medication reviews. It is intentionally limited to one supervised machine-learning task: **three-class classification**.

## Problem definition

Patient drug reviews contain personal descriptions of treatment effectiveness, side effects, and overall satisfaction. The information is valuable but unstructured and difficult to analyze manually at scale.

The model predicts one of three satisfaction classes:

| Original rating | Satisfaction class |
|---|---|
| 1-4 | low |
| 5-7 | medium |
| 8-10 | high |

The review text is the main signal. Optional structured metadata includes drug name, medical condition, useful-vote count, review length, word count, year, and month.

## Dataset

**Drug Review Dataset from Drugs.com — KUC Hackathon Winter 2018**

Kaggle dataset: `jessicali9530/kuc-hackathon-winter-2018`

Expected columns:

- `uniqueID`
- `drugName`
- `condition`
- `review`
- `rating`
- `date`
- `usefulCount`

The repository includes `data/drugsComTest_raw.csv`, so the entire pipeline can be demonstrated immediately. For the full experiment, also download the original training file from Kaggle.

## Methodology

The pipeline performs:

1. data validation and duplicate removal;
2. missing-value handling and conservative review-text cleaning;
3. conversion of ratings into low, medium, and high satisfaction;
4. exploratory data analysis;
5. TF-IDF extraction with word unigrams and bigrams;
6. optional one-hot and numeric metadata features;
7. training of Logistic Regression, Multinomial Naive Bayes, and Linear SVM;
8. evaluation with precision, recall, Macro F1, Weighted F1, and confusion matrices;
9. final-model selection by **Macro F1-score**.

The original numerical `rating` is never included in the model inputs. This prevents target leakage.

## Project structure

```text
patient-drug-review-analysis-main/
├── data/
│   └── drugsComTest_raw.csv
├── results/
│   ├── models/
│   ├── plots/
│   └── reports/
├── src/
│   ├── classification/
│   ├── evaluation/
│   ├── visualization/
│   ├── config.py
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── main.py
│   └── preprocessing.py
├── tests/
├── requirements.txt
└── README.md
```

## Setup and execution on Windows PowerShell

Run these commands from the project root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run a fast validation experiment on 10,000 rows:

```powershell
python -m src.main --train data\drugsComTest_raw.csv --sample-size 10000
```

Run all included rows:

```powershell
python -m src.main --train data\drugsComTest_raw.csv
```

Run only one or more selected models:

```powershell
python -m src.main --train data\drugsComTest_raw.csv --models logistic svm
```

Run text-only classification without structured metadata:

```powershell
python -m src.main --train data\drugsComTest_raw.csv --text-only
```

When both original Kaggle files are available:

```powershell
python -m src.main --train data\drugsComTrain_raw.tsv --test data\drugsComTest_raw.tsv
```

The official test file is then preserved as unseen test data rather than merged into training data.

## Running tests

Install pytest and run:

```powershell
pip install pytest
python -m pytest -q
```

## Outputs

After execution, `results/` contains:

- `classification_metrics.csv` — direct model comparison;
- `run_summary.json` — selected model and run configuration;
- `models/*.joblib` — trained pipelines;
- `reports/*_classification_report.csv` and `.txt`;
- `reports/*_confusion_matrix.csv`;
- EDA and confusion-matrix plots in `plots/`.

## Evaluation rationale

Accuracy is reported but is not the selection criterion. The dataset can be imbalanced, and the medium class may be less frequent or harder to distinguish. Macro F1 gives equal importance to low, medium, and high satisfaction, so it is the primary metric. Weighted F1 is retained to show performance adjusted for class frequency.

## Scope

The project does not treat clustering or regression as separate tasks. Its final scope is supervised three-class satisfaction classification and comparative evaluation of three classical NLP models.
