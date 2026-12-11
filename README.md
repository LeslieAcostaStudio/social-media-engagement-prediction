# Social Media Engagement Prediction: NLP & Machine Learning

## Project Overview

A graduate team project completed at Simon Business School exploring how natural language processing and machine learning can support data-driven content creation decisions within Tumblr's "Today I Cooked" community.

## Business Objective

Develop a predictive classification model to identify potentially high-engagement social media posts based on textual content and provide actionable insights to support content strategy.

## Project Scope

- 550 social media posts
- 440 training observations
- 110 test observations
- Two classification algorithms
- TF-IDF feature extraction
- Five-fold cross-validation

## Methodology

- Data collection through web scraping
- Text cleaning and preprocessing
- TF-IDF vectorization
- Multinomial Naive Bayes classification
- Logistic Regression with balanced class weights
- Model validation and performance evaluation
- Business insights and recommendations

## My Contributions

My primary responsibilities focused on model validation, performance evaluation, and analytical insights.

I compared classification models using accuracy, precision, recall, F1-score, confusion matrices, and ROC-AUC. I also implemented five-fold cross-validation as an additional evaluation technique.

My analysis emphasized the importance of identifying high-engagement posts rather than relying solely on overall accuracy, aligning model evaluation with the project's business objective.

## Original Project Results

| Metric | Naive Bayes | Logistic Regression |
|---|---:|---:|
| Accuracy | 67.3% | 73.6% |
| Precision | 100% | 62% |
| Recall | 10% | 72.5% |
| F1-score | 0.18 | 0.67 |
| ROC-AUC | Not reported | 0.795 |

Precision, recall, and F1-score refer to the high-engagement class.

Logistic Regression correctly identified 29 of 40 high-engagement posts, compared with 4 of 40 for Naive Bayes.

## Business Insights

The findings supported the potential use of predictive text analytics as a pre-publication decision-support tool, helping creators make more informed decisions about content, keywords, and writing styles.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- SciPy

## Limitations

- Relatively small dataset
- Imbalanced engagement classes
- Limited consideration of non-textual engagement drivers
- Binary engagement classification
- TF-IDF was fitted before the train-test split in the original implementation, introducing potential data leakage.

Future improvements include incorporating preprocessing into a machine learning pipeline, expanding the dataset, and evaluating additional features.

## Data Availability

The original dataset is not publicly included to respect the privacy of social media users. The Python script is provided to demonstrate the team's analytical methodology and is not independently executable without a compatible dataset.

## Acknowledgments

This project was completed collaboratively as part of CIS 434: Social Media & Text Analytics at Simon Business School. The repository showcases the team's implementation, with my individual contributions primarily focused on validation and analytical insights.
