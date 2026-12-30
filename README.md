# Financial Fraud Detection — ML Pipeline & Streamlit Web App

An end-to-end machine learning project that analyzes **6.36M+ financial transactions**, handles severe class imbalance (**0.13% fraud**), and deploys a real-time fraud prediction web application built with **Scikit-Learn** and **Streamlit**.

🔗 **Live Web App:** [Try it on Streamlit Community Cloud](https://fraud-detection-ml-rugved.streamlit.app/)

---

## Project Overview

Financial fraud detection is challenging because fraudulent transactions make up a tiny fraction of total volume. In this dataset of **6,362,620 transactions**, only **8,213 (0.13%)** are fraudulent—and the existing rule-based `isFlaggedFraud` system caught just **16** of them.

This project covers the complete workflow:
1. **Exploratory Data Analysis (EDA)** in Google Colab to uncover fraud patterns, transaction distributions, and balance anomalies.
2. **Preprocessing & Model Pipeline** combining `StandardScaler`, `OneHotEncoder`, and class-balanced `LogisticRegression` into a single serialized Scikit-Learn `Pipeline`.
3. **Real-Time Deployment** via a Streamlit web app hosted on Streamlit Community Cloud.

---

## Key EDA Insights

* **Dataset Scale & Cleanliness:** 6,362,620 rows, 11 columns, and **0 missing values**.
* **Severe Class Imbalance:** 6,354,407 legitimate transactions (`0`) vs. 8,213 fraudulent transactions (`1`).
* **Transaction Type Matters Most:** Fraud occurs **exclusively** in `TRANSFER` (0.77% fraud rate) and `CASH_OUT` (0.18% fraud rate). `PAYMENT`, `CASH_IN`, and `DEBIT` have a **0.00%** fraud rate.
* **Amount & Balance Patterns:** Transaction amounts span up to `92,445,516` (analyzed using log transformation). Even among transactions under 50,000, fraudulent entries tend to have higher amounts and frequently drain the sender's account balance.
* **Feature Selection Decisions:**
  * Dropped `step` (time) after verifying fraud occurs across all time steps without strong time dependence.
  * Dropped `nameOrig` and `nameDest` because account IDs rarely repeat (top senders appear at most 3 times; top fraud receivers at most 2 times).

---

## Model Pipeline & Evaluation

### Architecture
* **Input Features (6):** `type`, `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`
* **Train / Test Split:** 70% training (`4,453,834` rows) / 30% testing (`1,908,786` rows) with `stratify=y` and `random_state=42`.
* **Pipeline (`ColumnTransformer` + Classifier):**
  * Numeric features → `StandardScaler()`
  * Categorical feature (`type`) → `OneHotEncoder(drop='first')`
  * Classifier → `LogisticRegression(class_weight='balanced', max_iter=1000)`
* **Serialization:** Exported as `fraud_detection_model.pkl` via `joblib` (`scikit-learn==1.9.1`).

### Test Set Performance (1,908,786 Unseen Transactions)

| Metric | Value |
| :--- | :--- |
| **Overall Accuracy** | **94.67%** |
| **Fraud Recall (Class 1)** | **94%** (2,313 / 2,464 fraud cases caught) |
| **Fraud Precision (Class 1)** | **0.02** |
| **True Negatives (Legitimate Cleared)** | 1,804,823 |
| **False Positives (False Alarms)** | 101,499 |
| **False Negatives (Missed Fraud)** | 151 |
| **True Positives (Caught Fraud)** | 2,313 |

> **Why is precision low while recall is 94%?**  
> Using `class_weight='balanced'` forces the model to prioritize catching actual fraud on a 0.13% imbalanced dataset. In real-world fraud systems, missing fraud is far costlier than triggering a secondary verification step (like an OTP or review queue)—making this a strong high-recall baseline before threshold tuning or tree-based ensembles.

---

## Try the App (Sample Test Cases)

Use these inputs in the live web app to test both predictions:

| Parameter | Legitimate Sample (`0`) | Fraudulent Sample (`1`) |
| :--- | :--- | :--- |
| **Transaction Type** | `PAYMENT` | `TRANSFER` (or `CASH_OUT`) |
| **Amount** | `1000.00` | `500000.00` |
| **Old Balance (Sender)** | `10000.00` | `500000.00` |
| **New Balance (Sender)** | `9000.00` | `0.00` |
| **Old Balance (Receiver)** | `0.00` | `0.00` |
| **New Balance (Receiver)** | `0.00` | `500000.00` |

---

## Repository Structure

```text
fraud-detection-ml-app/
├── analysis_and_model.ipynb   # Google Colab notebook (EDA, training, evaluation, export)
├── fraud_detection.py         # Streamlit web application
├── fraud_detection_model.pkl  # Trained Scikit-Learn preprocessing + Logistic Regression pipeline
├── requirements.txt           # Pinned dependencies for local & cloud deployment
└── README.md                  # Project documentation
