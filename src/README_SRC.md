# Source package

Run the application from the repository root:

```bash
python -m src.main --train data/drugsComTest_raw.csv --sample-size 10000
```

The implementation covers EDA, preprocessing, three-class label creation, TF-IDF and metadata features, Logistic Regression, Naive Bayes, Linear SVM, model persistence, and Macro-F1-based selection.
