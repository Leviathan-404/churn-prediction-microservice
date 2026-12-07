import pytest
import pandas as pd


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "gender": ["Female", "Male", "Male", "Female", "Female", "Male"],
            "SeniorCitizen": [0, 0, 0, 0, 0, 1],
            "Partner": ["Yes", "No", "No", "No", "No", "No"],
            "Dependents": ["No", "No", "No", "No", "No", "No"],
            "tenure": [1, 34, 2, 45, 2, 8],
            "PhoneService": ["No", "Yes", "Yes", "No", "Yes", "Yes"],
            "MultipleLines": [
                "No phone service",
                "No",
                "No",
                "No phone service",
                "No",
                "Yes",
            ],
            "InternetService": [
                "DSL",
                "DSL",
                "DSL",
                "DSL",
                "Fiber optic",
                "Fiber optic",
            ],
            "OnlineSecurity": ["No", "Yes", "Yes", "Yes", "No", "No"],
            "OnlineBackup": ["Yes", "No", "Yes", "No", "No", "No"],
            "DeviceProtection": ["No", "Yes", "No", "Yes", "No", "Yes"],
            "TechSupport": ["No", "No", "No", "Yes", "No", "No"],
            "StreamingTV": ["No", "No", "No", "No", "No", "Yes"],
            "StreamingMovies": ["No", "No", "No", "No", "No", "Yes"],
            "Contract": [
                "Month-to-month",
                "One year",
                "Month-to-month",
                "One year",
                "Month-to-month",
                "Month-to-month",
            ],
            "PaperlessBilling": ["Yes", "No", "Yes", "No", "Yes", "Yes"],
            "PaymentMethod": [
                "Electronic check",
                "Mailed check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Electronic check",
                "Electronic check",
            ],
            "MonthlyCharges": [29.85, 56.95, 53.85, 42.30, 70.70, 99.65],
            "TotalCharges": ["29.85", "1889.5", "108.15", "1840.75", " ", "820.5"],
            "Churn": ["No", "No", "Yes", "No", "Yes", "Yes"],
        }
    )
