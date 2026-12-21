[![CI](https://github.com/Leviathan-404/churn-prediction-microservice/actions/workflows/main.yml/badge.svg)](https://github.com/Leviathan-404/churn-prediction-microservice/actions/workflows/main.yml)
![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![License](https://img.shields.io/github/license/Leviathan-404/churn-prediction-microservice)
![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)

# Telco Customer Churn Prediction API

A machine learning pipeline and FastAPI REST service that predicts customer churn probability, classifies customers into risk tiers, and provides suggested retention actions.

**Built with:** Python, Pandas, Scikit-learn, XGBoost, FastAPI, Pydantic, Pytest.

## Overview

Customer retention is an important challenge in the telecommunications industry. Identifying customers who are likely to leave allows businesses to prioritize retention efforts and make more informed decisions.

This project uses the IBM Telco Customer Churn dataset, containing 7,043 customer records with account, service, and billing information, to develop an end-to-end churn prediction solution.

The project covers data preprocessing, model development, evaluation, API development, input validation, and automated testing.

### Key Features

- **End-to-end preprocessing pipeline:** Handles missing values and categorical encoding alongside the trained model in a single serialized pipeline (`churn_pipeline.pkl`).
- **Machine learning classification:** Uses an XGBoost classifier to estimate customer churn probability.
- **Model evaluation:** Evaluates performance through 5-fold stratified cross-validation and a separate stratified holdout test set.
- **Risk classification:** Assigns customers to LOW, MEDIUM, or HIGH risk tiers based on predicted churn probability.
- **Retention recommendations:** Returns suggested actions corresponding to the customer's assigned risk tier.
- **REST API:** Exposes predictions through a FastAPI endpoint with Pydantic request validation.
- **Automated testing and quality checks:** Uses Pytest, pytest-cov, Black, Pylint, and GitHub Actions.

## Model Development & Evaluation

### Data Preprocessing

The preprocessing pipeline includes:

- Conversion of `TotalCharges` into a numeric format.
- Handling of missing numeric values using median imputation.
- Categorical feature encoding using OneHotEncoder.
- Integration of preprocessing and classification into a single Scikit-learn pipeline.

Keeping preprocessing and classification together helps ensure that the same transformations are applied during model training and inference.

### Dataset Split

| Dataset | Records | Purpose |
|---|---:|---|
| Training set | 5,634 | Model development and cross-validation |
| Holdout test set | 1,409 | Independent performance evaluation |
| Total | 7,043 | Original dataset |

The data was split using stratified sampling to preserve the target class distribution.

### Performance Summary

The following results were obtained during model evaluation:

| Metric | 5-Fold CV | Holdout Test |
|---|---:|---:|
| ROC-AUC | 0.8500 | 0.8444 |
| PR-AUC | 0.6711 | 0.6547 |
| Balanced Accuracy | 0.7543 | 0.7363 |
| Precision (Churn: Yes) | 0.6200 | 0.5900 |
| Recall (Churn: Yes) | 0.6500 | 0.6310 |
| F1-Score (Churn: Yes) | 0.6400 | 0.6098 |
| Accuracy | 0.8000 | 0.7857 |

**Cross-validation balanced accuracy by fold:**

`[0.7558, 0.7131, 0.7533, 0.7845, 0.7649]`

Mean balanced accuracy: **0.7543**

The evaluation results indicate that the model maintains reasonably consistent performance across cross-validation and the independent holdout set.

The precision and recall results also highlight the trade-off involved in identifying potential churners: some customers flagged as high risk may not actually leave, while some customers who eventually churn may not be identified.

## Risk Classification & Retention Recommendations

Instead of relying exclusively on a standard 0.50 classification threshold, the API translates predicted churn probabilities into three risk categories.

Let \(P\) represent the predicted probability of churn.

| Risk Tier | Probability Range | Suggested Follow-Up |
|---|---|---|
| LOW RISK | P < 0.30 | Maintain standard customer engagement and consider referral or upgrade opportunities. |
| MEDIUM RISK | 0.30 ≤ P < 0.65 | Improve customer engagement and explore suitable service or contract options. |
| HIGH RISK | P ≥ 0.65 | Prioritize proactive outreach, investigate customer concerns, and consider targeted retention offers. |

These thresholds are configurable business rules rather than probability thresholds learned directly by the classifier.

The API returns both the predicted probability and the corresponding risk category, allowing downstream applications to use either value.

## Exploratory Churn Patterns

Exploratory analysis of the dataset highlighted several patterns associated with customer churn:

- **Contract type:** Month-to-month customers exhibit higher churn tendencies than customers on longer-term contracts.
- **Customer tenure:** Customers with shorter tenures tend to show greater churn risk.
- **Support and security services:** Customers without services such as online security and technical support show higher churn tendencies.
- **Internet service:** Fiber-optic customers are among the customer groups worth examining more closely when investigating churn patterns.

These are observed associations in the dataset, not evidence that any individual factor directly causes churn.

## API Documentation

The FastAPI application provides the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Returns basic service information and status. |
| GET | `/health` | Checks service health and model readiness. |
| POST | `/predict` | Accepts customer information and returns a churn prediction. |

### Running the API

Start the application locally:

```bash
make run
```

The API will be available at:

`http://127.0.0.1:8000`

Interactive documentation:

- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

### Example Prediction Request

**Endpoint:** `POST /predict`

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 79.85,
  "TotalCharges": 958.2
}
```

### Example Prediction Response

```json
{
  "Churn_prediction": 1,
  "Churn_probability": 0.74,
  "Risk_level": "HIGH RISK",
  "Recommended_action": "Immediate proactive outreach required. Offer a 12-month contract lock in with a 15% discount or premium tech support."
}
```

*The response above illustrates the API response structure.*

### Input Validation

Pydantic validates incoming customer information before it reaches the prediction pipeline.

Invalid categorical values, negative tenure, and invalid numeric inputs are rejected with an HTTP `422 Unprocessable Entity` response.

The health endpoint also checks whether the model pipeline has been loaded successfully. If the model is unavailable, it returns HTTP `503 Service Unavailable`.

## Project Structure

```text
churn-prediction-microservice/
│
├── .github/
│   └── workflows/          # GitHub Actions workflows
│
├── data/                   # Telco Customer Churn dataset
│
├── models/
│   └── churn_pipeline.pkl  # Serialized preprocessing and model pipeline
│
├── notebooks/              # Exploratory analysis and experimentation
│
├── src/
│   ├── train.py            # Model training and evaluation
│   └── predict.py          # Prediction and supporting functions
│
├── tests/
│   ├── conftest.py
│   ├── test_app.py
│   ├── test_predict.py
│   └── test_train.py
│
├── app.py                  # FastAPI application and endpoints
├── Makefile                # Development and quality commands
├── requirements.txt        # Project dependencies
├── .gitignore
├── .python-version
├── LICENSE
└── README.md
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/churn-prediction-microservice.git
cd churn-prediction-microservice
```

Replace `YOUR_USERNAME` with your GitHub username.

### 2. Create a Virtual Environment

```bash
python -m venv churn
```

Activate it:

**Windows PowerShell:**

```powershell
.\churn\Scripts\Activate.ps1
```

**Windows Git Bash:**

```bash
source churn/Scripts/activate
```

**macOS / Linux:**

```bash
source churn/bin/activate
```

### 3. Install Dependencies

```bash
make install
```

Alternatively:

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Application

```bash
make run
```

**Note:** The serialized model pipeline must be available at `models/churn_pipeline.pkl` for the application to load successfully during startup.

## Development & Quality Checks

The project includes Makefile commands to simplify common development tasks.

| Command | Description |
|---|---|
| `make install` | Upgrades pip and installs project dependencies. |
| `make run` | Starts the FastAPI application using Uvicorn. |
| `make test` | Executes the Pytest test suite. |
| `make coverage` | Runs tests and generates coverage reports. |
| `make format` | Formats the codebase using Black. |
| `make lint` | Runs Pylint checks. |

Run the main quality checks together:

```bash
make test coverage format lint
```

The project also includes a GitHub Actions workflow for automated quality checks.

## Design Choices & Trade-offs

**Single Serialized Pipeline**

Combining preprocessing and classification into one pipeline reduces the risk of inconsistencies between training and inference. It also simplifies model loading and prediction in the API.

**Probability-Based Risk Tiers**

Returning a probability alongside a business-oriented risk category makes predictions easier to interpret and act upon. The thresholds can be adjusted as business requirements evolve.

**FastAPI and Pydantic**

FastAPI provides a lightweight REST interface, while Pydantic enforces structured input validation before prediction.

**Testing and Code Quality**

Pytest, coverage reporting, Black, Pylint, and GitHub Actions help maintain code quality and reduce regressions during development.

**Deployment Scope**

The current implementation focuses on a locally runnable, tested REST API. Docker containerization and cloud deployment are not included in this version.

## Future Improvements

- Docker containerization.
- Cloud deployment and monitoring.
- Model performance monitoring and retraining workflows.
- Expanded API integration and authentication.
- A dedicated dashboard for visualizing customer churn risk.

---

**Project:** Telco Customer Churn Prediction API  
**Technologies:** Python · FastAPI · Scikit-learn · XGBoost · Pandas · Pytest
