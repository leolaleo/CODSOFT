# Churn, fraud and film genres

**CodSoft · Machine learning in Python**

Three classification problems, each with a different way to get the answer wrong. A churn model can miss customers who leave. A fraud detector can flag too many legitimate purchases. A genre classifier can mistake a thriller for a drama.

[Customer churn](customer_churn_prediction.py) · [Credit card fraud](credit_card_fraud_detection.py) · [Movie genres](movie_genre_classification.py)

## 01  Customer churn

**Which customers are likely to leave the bank?** I removed names and account identifiers, encoded geography and gender, then trained a random forest to predict `Exited`.

The script reports performance on a 20% holdout and runs a five-fold grid search. The feature importance chart comes from the 100-tree baseline. To see how many departing customers the model catches, read **recall for class 1** in the classification report.

## 02  Credit card fraud

**How many transactions would someone have to review to catch one fraudulent payment?** Precision gives a practical answer. At 20% precision, for example, a reviewer would check five flagged transactions per confirmed case on average.

The script explores transaction amounts and purchase categories, applies SMOTE to balance the training data, then fits a random forest on a 10,000-row sample. It produces a confusion matrix, a ROC curve and a separate test report.

> **Evaluation note**  Oversampling happens before the internal validation split, so related synthetic examples can appear on both sides. Use the separate test file for precision, recall and F1. The final ROC score uses hard labels. A threshold-based AUC comparison would require probabilities.

## 03  Movie genre classification

**Can a plot summary give away the genre?** The script removes punctuation and English stop words, learns a TF-IDF vocabulary from training descriptions and compares logistic regression with a linear support vector machine.

Read across a row of the confusion matrix to see which genres the model confuses. The script pools the two labeled files and makes a stratified 50/50 split. Its scores describe that split, rather than the original competition test set.

## Run one project

The scripts use Google Colab paths. Upload the files for your chosen project to `/content/` along with its Python script. The datasets are external.

| Script | Input files |
| :--- | :--- |
| [customer_churn_prediction.py](customer_churn_prediction.py) | `Churn_Modelling.csv` |
| [credit_card_fraud_detection.py](credit_card_fraud_detection.py) | `fraudTrain.csv`, `fraudTest.csv` |
| [movie_genre_classification.py](movie_genre_classification.py) | `train_data.txt`, `test_data.txt`, `test_data_solution.txt` |

Run these cells in Colab, replacing the script name as needed.

```python
%pip install -q pandas numpy matplotlib seaborn scikit-learn imbalanced-learn nltk
```

```python
%run /content/customer_churn_prediction.py
```

The movie script downloads the NLTK stop-word list on first use. The fraud script converts one-hot features to dense arrays, so the full dataset can require substantial memory.

**Tools**  Python · pandas · NumPy · scikit-learn · imbalanced-learn · NLTK · Matplotlib · Seaborn
