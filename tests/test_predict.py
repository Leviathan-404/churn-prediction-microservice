# pylint: disable=redefined-outer-name
import pytest

from src.predict import get_risk_level, predict_churn
from src.train import build_pipeline, build_transformer, data_preprocessing


@pytest.fixture
def sample_customer():
    """Return a representative single customer record for inference tests."""
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.35,
        "TotalCharges": 70.35,
    }


@pytest.fixture
def fitted_pipeline(sample_df):
    """Fit a pipeline on sample_df so inference tests don't depend on disk state."""
    X_train, _, y_train, _ = data_preprocessing(sample_df)
    transformer = build_transformer(X_train)
    pipeline = build_pipeline(transformer)
    pipeline.fit(X_train, y_train)
    return pipeline


@pytest.fixture
def churn_results(sample_customer, fitted_pipeline):
    """Run predict_churn with an injected pipeline for deterministic testing."""
    return predict_churn(sample_customer, pipeline=fitted_pipeline)


def test_to_predict_churn(churn_results):
    """Verify predict_churn returns a dictionary."""
    assert isinstance(churn_results, dict)


def test_probability(churn_results):
    """Verify churn probability stays within [0, 1]."""
    assert 0 <= churn_results["Churn_probability"] <= 1


def test_keys(churn_results):
    """Verify all expected output keys are present."""
    assert "Churn_prediction" in churn_results
    assert "Churn_probability" in churn_results
    assert "Risk_level" in churn_results
    assert "Recommended_action" in churn_results


def test_risk_levels():
    """Verify probability thresholds map to expected risk tiers."""
    assert get_risk_level(0.8) == "HIGH RISK"
    assert get_risk_level(0.5) == "MEDIUM RISK"
    assert get_risk_level(0.2) == "LOW RISK"
