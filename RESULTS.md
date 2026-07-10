# Results

## Overview

This project predicts patient satisfaction from medication reviews using a three-class classification setup:

- **low satisfaction** — ratings 1–4
- **medium satisfaction** — ratings 5–7
- **high satisfaction** — ratings 8–10

The original numerical rating is used only to create the target label. It is not included as an input feature, which prevents target leakage.

The final model is a **balanced Linear SVM** trained on TF-IDF text features together with selected metadata.

---

## Dataset used for the reported experiment

The results below were obtained from `drugsComTest_raw.csv`.

After cleaning invalid rows and removing exact duplicates, the dataset contained **53,758 reviews**. A stratified 80/20 split with `random_state=42` produced:

| Class | Training rows | Test rows | Total |
|---|---:|---:|---:|
| low | 10,796 | 2,699 | 13,495 |
| medium | 6,336 | 1,584 | 7,920 |
| high | 25,874 | 6,469 | 32,343 |
| **Total** | **43,006** | **10,752** | **53,758** |

The class distribution is clearly imbalanced, especially because high-satisfaction reviews are much more frequent than medium-satisfaction reviews. For that reason, **Macro F1** was used as the main evaluation metric instead of accuracy.

---

## Final feature setup

The final text representation uses:

```python
TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.95,
    sublinear_tf=True,
    stop_words=None,
)
```

This setup keeps both individual words and two-word phrases. Bigrams were especially useful for phrases such as:

- `not effective`
- `worked well`
- `side effects`

Stop-word removal was disabled so that important negations such as `not`, `no`, and `never` remain available to the model.

The model also uses the following metadata:

- `drugName`
- `condition`
- `usefulCount`
- review character count
- review word count
- review year
- review month

---

## Models tested during development

Three classifiers were evaluated:

1. Logistic Regression
2. Multinomial Naive Bayes
3. Linear SVM

| Model | Macro precision | Macro recall | Macro F1 | Weighted F1 | Medium F1 |
|---|---:|---:|---:|---:|---:|
| **Linear SVM** | **0.6962** | 0.6827 | **0.6866** | **0.7795** | 0.4240 |
| Logistic Regression | 0.6671 | **0.6879** | 0.6749 | 0.7598 | **0.4374** |
| Naive Bayes | 0.6982 | 0.4778 | 0.4605 | 0.6295 | 0.0075 |

Linear SVM achieved the best overall balance across all three classes, so it was selected as the final model.

Logistic Regression performed slightly better on the medium class alone, but its overall Macro F1 was lower. Naive Bayes performed poorly because it almost never identified medium-satisfaction reviews correctly.

---

## Linear SVM tuning

Several values of the regularization parameter `C` were tested.

| C | Macro F1 | Medium F1 | Observation |
|---:|---:|---:|---|
| 0.1 | 0.6344 | 0.3486 | Too much regularization; weak medium recall |
| **0.5** | **0.6556** | **0.3967** | Best result before improving TF-IDF |
| 1.0 | 0.6499 | 0.3907 | Slightly weaker than `C=0.5` |
| 2.0 | 0.6494 | 0.3931 | No meaningful improvement |
| 5.0 | 0.6445 | 0.3919 | Lower score and a convergence warning |

After choosing `C=0.5`, the TF-IDF configuration was improved by adding bigrams, setting `min_df=3`, using sublinear term frequency, and keeping stop words. This increased Macro F1 from **0.6556** to **0.6866**.

The final classifier is:

```python
LinearSVC(
    C=0.5,
    class_weight="balanced",
    random_state=42,
)
```

---

## Final evaluation

### Per-class results

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| low | 0.7387 | 0.7866 | 0.7619 | 2,699 |
| medium | 0.4889 | 0.3744 | 0.4240 | 1,584 |
| high | 0.8611 | 0.8872 | 0.8739 | 6,469 |

### Aggregate results

| Metric | Value |
|---|---:|
| Macro precision | 0.6962 |
| Macro recall | 0.6827 |
| **Macro F1** | **0.6866** |
| Weighted F1 | 0.7795 |

Macro F1 is the main result because it gives the same importance to low, medium, and high satisfaction, regardless of how many examples each class contains.

---

## What the results show

The model performs best on high-satisfaction reviews and also handles low-satisfaction reviews well.

The medium class is much harder. Reviews rated from 5 to 7 often describe mixed experiences. A medication may have helped while also causing unpleasant side effects, or it may have provided only partial improvement. That kind of language overlaps naturally with both low and high satisfaction.

The medium class is also the smallest class in the training data. Balanced class weights help the model pay more attention to it, but they cannot fully solve the ambiguity in the class definition.

For that reason, the medium-class F1-score of **0.4240** is the main limitation of the final model.

---

## Final project scope

The final version of the project contains:

- one supervised classification task
- three target classes: low, medium, and high satisfaction
- one final classifier: balanced Linear SVM
- TF-IDF unigrams and bigrams
- selected categorical and numeric metadata
- Macro F1 as the main evaluation metric
- per-class precision, recall, and F1-score
- a confusion matrix for error analysis

The final version does **not** include:

- clustering
- regression
- runtime comparison of multiple models
- the original rating as an input feature
- accuracy as a model-selection metric

The previous Logistic Regression, Naive Bayes, and tuning experiments remain available through the Git history and are summarized above.

---

## Reproducibility

To reproduce the experiment reported in this file:

```powershell
python -m src.main --train data\drugsComTest_raw.csv
```

To use the official Kaggle train and test files:

```powershell
python -m src.main `
  --train data\drugsComTrain_raw.csv `
  --test data\drugsComTest_raw.csv
```

Results from the official train/test split should replace the internal-split results above before the final submission if that run is used as the final experiment.

---

## Conclusion

The final balanced Linear SVM provides the strongest overall class-balanced performance among the tested classical machine-learning models.

Its final **Macro F1-score is 0.6866**.

The model is effective at separating clearly negative and clearly positive reviews, while mixed and moderate experiences remain more difficult to classify. This is consistent with the nature of the medium satisfaction class rather than being only a model-training issue.
