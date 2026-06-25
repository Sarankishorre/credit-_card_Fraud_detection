# Credit Card Fraud Detection

An end-to-end machine learning project that detects fraudulent credit card transactions using a `RandomForestClassifier`, with a focus on handling severe class imbalance and tuning the decision threshold for real-world usability.

**Dataset:** [Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud) — Kaggle / ULB Machine Learning Group

---

## Problem Statement

Credit card companies need to recognize fraudulent transactions so customers aren't charged for purchases they didn't make. This project builds a binary classification model that flags a transaction as fraudulent (`1`) or genuine (`0`).

## Objectives

- Explore and understand the structure of a highly imbalanced transaction dataset
- Engineer a clean train / validation / test split with proper feature scaling
- Train a classifier that is sensitive to the rare fraud class
- Tune the decision threshold (instead of relying on the default 0.5) to balance precision and recall
- Evaluate the final model using metrics suited to imbalanced classification (Confusion Matrix, Precision, Recall, F1-score, ROC-AUC)

---

## Project Workflow

| Step | Description |
|------|-------------|
| 1 | Load dataset & required libraries, check for missing values |
| 2 | Exploratory Data Analysis — class balance, amount distribution, feature distributions, correlation |
| 3 | Feature Engineering — train / validation / test split, feature scaling |
| 4 | Model Building, Threshold Tuning & Evaluation |
| 5 | Conclusion & Key Takeaways |

---

## Dataset Overview

| Property | Detail |
|---|---|
| Source | Credit Card Fraud Detection dataset, Kaggle (ULB Machine Learning Group) |
| Total transactions | 284,807 |
| Fraudulent transactions | 492 (≈ 0.17%) |
| Genuine transactions | 284,315 (≈ 99.83%) |
| Total columns | 31 — `Time`, `Amount`, `V1`–`V28` (features) + `Class` (target) |
| `Time` | Seconds elapsed between each transaction and the first transaction in the dataset |
| `Amount` | Transaction amount |
| `V1`–`V28` | Anonymized features obtained via PCA, used to protect sensitive customer information |
| `Class` | Target variable — `0` = Genuine, `1` = Fraud |

> **Note:** `creditcard.csv` is not included in this repository due to GitHub's file size limits. Download it directly from [Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud) and place it in the project root before running the notebooks.

No missing values were found in the dataset, so no imputation/preprocessing for missing data was required.

---

## Exploratory Data Analysis (EDA)

- The dataset is **highly imbalanced** — fraud cases make up only about 0.17% of all transactions.
- Fraudulent transactions tend to be **clustered at lower amounts**, while genuine transactions span a much wider range, including very high values.
- Several PCA components (e.g. `V14`, `V12`, `V10`, `V17`) show **visibly different distributions** between genuine and fraud classes, while others overlap heavily and add little discriminative value on their own.
- No single feature is strongly correlated with `Class` individually — the predictive power comes from **combining multiple features together**.

---

## Feature Engineering

- Split features (`V1`–`V28`, `Time`, `Amount`) from the target (`Class`)
- **Train / Validation / Test split**:
  - 75% → Training
  - Remaining 25% further split into Validation (30%) and Test (70%)
  - Validation set is used to find the optimal decision threshold; Test set is used for final, unbiased evaluation
- **Feature scaling** via `StandardScaler` — since `Time`, `Amount`, and PCA components are on different scales

---

## Model Building

A **`RandomForestClassifier`** was trained with:

```python
model = RandomForestClassifier(n_estimators=100, max_depth=5, class_weight="balanced")
```

`class_weight="balanced"` is used so the model penalizes misclassifying the rare fraud class more heavily, instead of memorizing the majority class.

```
weight_class_i = n_samples / (n_classes * n_samples_i)
```

---

## Threshold Tuning

Since accuracy is misleading on imbalanced data, the **decision threshold** was tuned using the F1-score on the validation set (instead of the default 0.5), prioritizing a strong recall (catching frauds) while improving precision (reducing false alarms).

### Baseline Performance (Default Threshold = 0.5)

| Metric | Genuine (0) | Fraud (1) |
|---|---|---|
| Precision | 1.00 | 0.28 |
| Recall | 1.00 | 0.85 |
| F1-score | 1.00 | 0.42 |

| Overall | Value |
|---|---|
| Accuracy | 0.9960 |
| ROC-AUC | 0.9755 |

### Performance After Threshold Optimization (≈ 0.884)

| Metric | Genuine (0) | Fraud (1) |
|---|---|---|
| Precision | 1.00 | 0.83 |
| Recall | 1.00 | 0.76 |
| F1-score | 1.00 | 0.79 |

Compared to the baseline, **precision on fraud detection improves substantially (0.28 → 0.83)** with only a modest drop in recall (0.85 → 0.76) — a much better balance for a real-world fraud detection system.

---

## Probability Separation Check

| | Min | Mean | Max |
|---|---|---|---|
| Fraud transactions | 0.046 | **0.834** | 0.999 |
| Genuine transactions | 0.032 | **0.084** | 0.998 |

The clear gap between mean predicted probabilities (0.834 vs 0.084) confirms the model has learned a meaningful decision boundary rather than memorizing the data.

---

## Key Takeaways

- The dataset is extremely imbalanced (≈ 0.17% fraud), so **accuracy alone is a misleading metric** — precision, recall, F1-score, and ROC-AUC give a much clearer picture of model performance.
- `class_weight="balanced"` lets the model focus on the minority class without needing to resample the data.
- Tuning the decision threshold (rather than using the default 0.5) significantly improved precision (0.28 → 0.83) while keeping recall reasonably high (0.76) — a far more usable model in practice.
- The clear separation between mean predicted probabilities for fraud vs. genuine transactions confirms the model learned genuine patterns, not noise.

---

## Project Structure

```
credit-card-fraud-detection/
├── credit_card_fraud_detection_new.ipynb     # Main notebook
├── credit_card_fraud_detection_new22.ipynb   # Additional notebook
├── corr_with_class.png                       # Correlation heatmap output
├── creditcard.csv                            # Dataset (not included — see note above)
├── unseen_transactions.csv                   # Sample unseen data for testing
└── README.md
```

## Tech Stack

- Python
- pandas, numpy
- matplotlib, seaborn
- scikit-learn (`RandomForestClassifier`, `StandardScaler`, `train_test_split`, metrics)

## How to Run

1. Clone this repository
2. Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud) and place it in the project root
3. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```
4. Open and run `credit_card_fraud_detection_new.ipynb` in Jupyter Notebook / JupyterLab / VS Code
