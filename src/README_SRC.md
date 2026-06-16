# src folder

This folder contains the implementation for the project:

**Machine Learning Analysis of Patient Drug Reviews**

## Main tasks

1. Load the Drug Review Dataset.
2. Clean and preprocess review text.
3. Create sentiment labels from ratings.
4. Train classification models:
   - Logistic Regression
   - Naive Bayes
   - SVM
5. Run clustering:
   - K-Means
   - Gaussian Mixture Models
6. Save evaluation metrics and plots.

## Example run

```bash
python src/main.py --train data/drugsComTrain_raw.tsv --test data/drugsComTest_raw.tsv
```

For faster testing:

```bash
python src/main.py --train data/drugsComTrain_raw.tsv --test data/drugsComTest_raw.tsv --sample-size 20000
```

To skip clustering:

```bash
python src/main.py --train data/drugsComTrain_raw.tsv --test data/drugsComTest_raw.tsv --skip-clustering
```
