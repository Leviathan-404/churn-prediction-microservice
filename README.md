[![CI](https://github.com/Leviathan-404/churn-prediction-microservice/actions/workflows/main.yml/badge.svg)](https://github.com/Leviathan-404/churn-prediction-microservice/actions/workflows/main.yml)
![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![License](https://img.shields.io/github/license/Leviathan-404/churn-prediction-microservice)
![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)

# Telco Customer Churn Prediction

A FastAPI service and machine learning pipeline built with Python and `scikit-learn` that estimates customer churn probability and assigns risk tiers (`LOW RISK`, `MEDIUM RISK`, `HIGH RISK`).

## Overview
Keeping existing telecom customers is usually much cheaper than signing up new ones. Using the IBM Telco Customer Churn dataset (`7,043` customer records covering account, service, and billing details), this project covers data cleaning, model training, API validation, and risk grouping:

- **Consistent Preprocessing:** Turns blank or space-only values in `TotalCharges` (common for brand-new accounts) into missing values (`NaN`) and keeps all cleaning, encoding, and scaling inside one `scikit-learn` pipeline (`churn_pipeline.pkl`) so training and serving use the exact same steps.
- **Cross-Validation & Holdout Checks:** Evaluates the model with 5-fold stratified cross-validation (`n = 5,634`) and a held-out stratified test split (`n = 1,409`).
- **Risk Tiers:** Turns predicted churn probabilities into three clear buckets (`LOW RISK`, `MEDIUM RISK`, `HIGH RISK`) to help prioritize retention follow-ups.
- **Automated Checks:** Runs `pytest`, `pytest-cov`, `black`, and `pylint` locally and in GitHub Actions.

### Current Status & Next Ideas
- [x] Saved preprocessing and classification pipeline (`churn_pipeline.pkl`)
- [x] 5-fold cross-validation and holdout test evaluation
- [x] FastAPI `/predict` endpoint with Pydantic validation and `pytest` tests
- [x] GitHub Actions workflow for linting and tests
- [ ] Summary dashboard grouped by churn risk tier

## Model Evaluation & Retention Tiers

### Performance Summary
Results from 5-fold stratified cross-validation (`n = 5,634`) and a held-out stratified test split (`n = 1,409`) using `churn_pipeline.pkl`:

| Metric | 5-Fold CV | Holdout Test | Notes |
| :--- | :--- | :--- | :--- |
| **ROC-AUC** | `0.8500` | `0.8444` | Separates churning and staying customers well across thresholds. |
| **PR-AUC** | `0.6711` | `0.6547` | Holds up well given roughly 26.5% churn in the data. |
| **Balanced Accuracy** | `0.7543` | `0.7363` | Steady across folds (`[0.7558, 0.7131, 0.7533, 0.7845, 0.7649]`) and the test split. |
| **Precision (Churn / `Yes`)** | `0.6200` | `0.5900` | Around three out of five flagged accounts actually churn, keeping outreach targeted. |
| **Recall (Churn / `Yes`)** | `0.6500` | `0.6310` | Catches over three out of five churning accounts before they leave. |
| **F1-Score (Churn / `Yes`)** | `0.6400` | `0.6098` | Balances catching churners against false alarms. |
| **Accuracy (Overall)** | `0.8000` | `0.7857` | `0.80` across `5,634` CV rows (`No`: `0.87` precision / `0.86` recall / `0.87` F1, `n = 4,139`; `Yes`: `0.62` precision / `0.65` recall / `0.64` F1, `n = 1,495`) and `0.7857` on the `1,409`-row holdout split. |

- **Per-Fold Balanced Accuracy:** `[0.7558, 0.7131, 0.7533, 0.7845, 0.7649]` (Mean: `0.7543`)
- **CV Classification Summary (`n = 5,634`):** Overall accuracy `0.80` (`macro avg`: `0.75`, `weighted avg` F1: `0.80`); `No` (`n = 4,139`) F1 `0.87`, `Yes` (`n = 1,495`) F1 `0.64`.

### Risk Tier Mapping & Retention Actions
Rather than using a single `0.50` cutoff, predicted churn probabilities ($P(\text{churn})$) map to three practical groups:

| Risk Tier | Probability Range | Typical Customer | Suggested Follow-Up |
| :--- | :--- | :--- | :--- |
| **LOW RISK** | $P < 0.30$ | Longer tenure or multi-month/term contract with steady payments | Normal account check-ins; no need for extra retention discounts. |
| **MEDIUM RISK** | $0.30 \le P < 0.65$ | Month-to-month plan with moderate tenure or few add-ons | Helpful usage tips, plan info, or term-contract options. |
| **HIGH RISK** | $P \ge 0.65$ | Newer month-to-month fiber customers without tech support or online security | Direct outreach, support check, or targeted retention offer. |

### What Drives Churn Most
- **Contract Length:** Month-to-month customers leave much more often than 1-year or 2-year contract customers.
- **Early Tenure:** Customers in their first 1 to 12 months churn more often than longer-tenured ones.
- **Support & Security Add-Ons:** Accounts without online security or tech support—especially on fiber internet—tend to churn at higher rates.

## Project Structure
```text
├── .github/workflows/   # GitHub Actions workflow for linting and tests
├── data/                # Telco Customer Churn dataset
├── models/              # Saved scikit-learn pipeline (churn_pipeline.pkl)
├── notebooks/           # Exploratory notebook (t_book.ipynb)
├── src/                 # Training and prediction code (train.py, predict.py)
├── tests/               # Pytest files (conftest.py, test_app.py, test_predict.py, test_train.py)
├── .gitignore           # Ignored files and virtual environments
├── .python-version      # Python version for the project
├── app.py               # FastAPI app and routes
├── LICENSE              # Project license
├── Makefile             # Commands for setup, tests, coverage, formatting, linting, and running
├── README.md            # Project overview, metrics, and setup guide
└── requirements.txt     # Python packages needed to run the project
