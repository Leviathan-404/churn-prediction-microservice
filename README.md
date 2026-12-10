[![CI](https://github.com/Leviathan-404/churn-prediction-microservice/actions/workflows/main.yml/badge.svg)](https://github.com/Leviathan-404/churn-prediction-microservice/actions/workflows/main.yml)
![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![License](https://img.shields.io/github/license/Leviathan-404/churn-prediction-microservice)
![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)

# Telco Customer Churn Prediction

Production-oriented customer churn scoring pipeline built with Python, `scikit-learn`, and automated CI checks—translating subscriber risk probabilities into prioritized retention tiers.

## Overview
Acquiring a new telecommunications subscriber typically costs substantially more than retaining an existing one. Using the IBM Telco Customer Churn dataset (`7,043` records across demographic, contract, service, and billing attributes), this project demonstrates end-to-end data hygiene, leak-free modeling, and actionable business segmentation:

* **Leak-Free Preprocessing & Edge-Case Handling:** Coerces blank/whitespace strings in `TotalCharges` (common in new accounts) to `NaN` and keeps all imputation, encoding, and scaling inside a single `scikit-learn` `ColumnTransformer` pipeline (`churn_pipeline.pkl`) so training and inference stay identical.
* **Rigorous Validation:** Benchmarks generalization using 5-fold stratified cross-validation (`n = 5,634`) alongside a held-out stratified test set (`n = 1,409`).
* **Actionable Business Mapping:** Converts raw churn probabilities into three operational retention tiers (**Low**, **Medium**, **High**) aligned with outreach cost and retention urgency.
* **Automated Quality Gates:** Enforces code style and test reliability on every commit via `pylint`, `pytest`, and GitHub Actions CI.

### Current Scope & Planned Extensions
* [x] Unified preprocessing and classification pipeline (`churn_pipeline.pkl`)
* [x] 5-fold stratified CV and holdout test evaluation
* [x] Automated CI workflow with `pylint` and `pytest`
* [ ] FastAPI `/predict` inference service with Pydantic schema validation
* [ ] Executive BI dashboard segmented by retention risk tier

## Model Evaluation & Retention Tiers

### Performance Summary
Evaluated on a held-out stratified test split (`n = 1,409`) and 5-fold stratified cross-validation (`n = 5,634`) using `churn_pipeline.pkl`:

| Metric | Holdout Test | 5-Fold CV (Churn Class) | Operational Takeaway |
| :--- | :--- | :--- | :--- |
| **ROC-AUC** | `0.8444` | — | Strong rank separation between churning and retained customers across decision thresholds. |
| **PR-AUC** | `0.6547` | — | Solid precision-recall balance under class imbalance (~26.5% churn base rate). |
| **Recall (Churn)** | `0.6310` | `0.6500` | Catches nearly two-thirds of churning accounts before cancellation—limiting missed-revenue losses. |
| **Precision (Churn)** | `0.5900` | `0.6200` | Keeps retention offers focused on genuine at-risk accounts rather than blanket discounts. |
| **F1-Score (Churn)** | `0.6098` | `0.6400` | Balanced trade-off between catching churners and controlling outreach overhead. |
| **Balanced Accuracy** | — | `0.7543` | Consistent class-balanced performance across cross-validation folds. |

### Risk Tier Mapping & Retention Actions
Instead of relying on a single `0.50` cutoff, predicted churn probabilities ($P(\text{churn})$) group accounts into actionable retention tiers:

| Risk Tier | Probability Range | Typical Subscriber Profile | Recommended Retention Action |
| :--- | :--- | :--- | :--- |
| **Low Risk** | $P < 0.30$ | Longer-tenure or term-contract subscribers with steady billing | Standard lifecycle engagement; avoid unnecessary promotional discounting. |
| **Medium Risk** | $0.30 \le P < 0.65$ | Month-to-month accounts with moderate tenure or single/limited add-ons | Automated onboarding tips, bundle education, or term-plan upgrade prompts. |
| **High Risk** | $P \ge 0.65$ | Early-tenure, month-to-month fiber accounts without tech support/security add-ons | Priority retention outreach, targeted contract incentives, or proactive support follow-up. |

### Key Churn Drivers
* **Contract Structure:** Month-to-month agreements carry markedly higher churn risk than 1-year or 2-year contracts.
* **Early Tenure Window:** New subscribers in their first 1–12 months are far more likely to leave than established customers.
* **Support & Security Add-Ons:** Subscribers without online security or technical support—especially on fiber-optic plans—show elevated churn risk.

## Project Structure
```text
├── .github/workflows/   # GitHub Actions CI (linting + unit tests)
├── data/                # Telco Customer Churn dataset
├── models/              # Serialized scikit-learn pipeline (churn_pipeline.pkl)
├── notebooks/           # Exploratory notebooks (t_book.ipynb)
├── src/                 # Training and scoring modules (train.py, predict.py)
├── tests/               # Pytest test suite (conftest.py, test_app.py, test_predict.py, test_train.py)
├── .gitignore           # Ignored files and environments
├── .python-version      # Python version specification
├── app.py               # FastAPI inference service
├── LICENSE              # Repository license
├── main.py              # Entrypoint script
├── Makefile             # Standard commands for lint, test, and workflows
├── README.md            # Project documentation and evaluation summary
└── requirements.txt     # Python dependencies
