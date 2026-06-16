# Machine Learning Analysis of Patient Drug Reviews: Rating Prediction and Medication Pattern Discovery

**Author:**
Andjela Ristic SV67/2022

## 1. Motivation

When people are prescribed a medication, they often look for experiences from other patients before deciding whether they feel comfortable using it. Websites such as Drugs.com contain thousands of reviews where people describe how a medication affected them, whether it helped their condition, and what side effects they experienced.

While these reviews can be very useful, there are simply too many of them for a person to read and analyze manually. This made me wonder whether machine learning could automatically identify patterns in patient experiences and determine what makes a review positive or negative.

I chose this topic because it combines healthcare, natural language processing, and machine learning, while also working with real-world data created by actual patients rather than artificially generated examples.

## 2. Research Questions

The main goal of this project is to investigate whether patient satisfaction can be predicted from written drug reviews.

More specifically, I would like to answer the following questions:

* Can a machine learning model correctly determine whether a patient had a positive or negative experience with a medication?
* Which classification algorithm performs best on this task?
* Are there groups of medications or reviews that naturally share similar characteristics?
* Which words and expressions appear most often in positive and negative reviews?

The project uses the Drug Review Dataset collected from Drugs.com. The dataset contains more than 200,000 patient reviews and includes information such as the drug name, medical condition, review text, rating, review date, and usefulness score.

To simplify the classification task, reviews with ratings of 7 or higher will be treated as positive, while reviews with ratings below 7 will be treated as negative.

## 3. Related Work

Patient reviews have become an increasingly popular source of information in healthcare research. Previous studies have shown that machine learning models can successfully analyze written reviews and identify useful information about treatment effectiveness, side effects, and patient satisfaction.

In the field of sentiment analysis, algorithms such as Naive Bayes, Logistic Regression, and Support Vector Machines are frequently used to classify text as positive or negative. Similar approaches have also been applied to medical reviews, where researchers try to understand how patients feel about different medications and treatments.

The findings from previous research suggest that review text contains enough information for machine learning models to make useful predictions, which makes this dataset a suitable choice for further investigation.

## 4. Methodology

The project will follow several steps.

The first step will be data exploration in order to better understand the dataset and identify potential issues such as missing values, duplicated entries, or highly imbalanced classes.

After that, the review text will be cleaned by converting all characters to lowercase, removing punctuation, and eliminating unnecessary words that do not carry meaningful information.

Since machine learning algorithms cannot work directly with raw text, the reviews will be transformed into numerical features using TF-IDF vectorization.

Several additional features will also be considered, including the drug name, medical condition, usefulness score, review length, and date-related information.

For the classification task, the following algorithms will be evaluated:

* Logistic Regression
* Naive Bayes
* Support Vector Machine (SVM)

In addition to classification, clustering techniques will be used to explore hidden structures within the dataset. K-Means and Gaussian Mixture Models will be applied in order to determine whether reviews or medications naturally form meaningful groups.

## 5. Discussion

The dataset will be divided into training and testing subsets. Model performance will be evaluated on unseen data to ensure that the results reflect the model's ability to generalize rather than memorize the training examples.

For the classification task, the following metrics will be used:

* Accuracy
* Precision
* Recall
* F1-score

For clustering, the quality of the obtained clusters will be evaluated using the Silhouette Score together with manual interpretation of the discovered groups.

Different model configurations and hyperparameter values will be tested in order to find the most effective solution.

After training, the results of all models will be compared and analyzed. Special attention will be given to incorrectly classified reviews in order to better understand common sources of error and possible limitations of the approach.

Finally, the project will investigate which words contribute the most to positive and negative predictions and whether the discovered clusters correspond to meaningful medication usage patterns.

## 6. References

1. Drug Review Dataset (Drugs.com), UCI Machine Learning Repository.
2. Pedregosa et al., Scikit-learn: Machine Learning in Python.
3. Jurafsky, D., Martin, J. H., Speech and Language Processing.
4. Manning, C., Raghavan, P., Schütze, H., Introduction to Information Retrieval.
5. Han, J., Kamber, M., Pei, J., Data Mining: Concepts and Techniques.
