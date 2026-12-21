"""Direct integration tests for the FastAPI Telco Churn prediction service."""

from unittest.mock import MagicMock

import app as app_module
from fastapi.testclient import TestClient

from app import app


def _valid_customer_payload() -> dict:
    """Return a valid subscriber payload matching CustomerData."""
    return {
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
        "MonthlyCharges": 84.5,
        "TotalCharges": 1014.0,
    }


def test_root_status():
    """Verify root endpoint returns online status and API name."""
    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert response.json() == {
            "api_name": "Telco Churn Prediction API",
            "status": "online",
        }


def test_health_check():
    """Verify health endpoint returns healthy and model-loaded status."""
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {
            "status": "healthy",
            "model_loaded": True,
        }


def test_health_returns_503_when_model_missing():
    """Verify /health returns 503 when no model is available."""
    with TestClient(app) as client:
        client.app.state.model = None

        response = client.get("/health")

        assert response.status_code == 503
        assert response.json() == {"detail": "Model not loaded"}


def test_model_loaded_once_at_startup(monkeypatch):
    """Verify the model is loaded once during application startup."""

    mock_model = MagicMock()
    mock_loader = MagicMock(return_value=mock_model)

    monkeypatch.setattr(app_module, "load_pipeline", mock_loader)

    with TestClient(app_module.app) as client:
        assert mock_loader.call_count == 1
        assert client.app.state.model is mock_model


def test_predict_valid_input():
    """Verify /predict scores a real payload and returns expected keys and types."""
    with TestClient(app) as client:
        payload = _valid_customer_payload()
        response = client.post("/predict", json=payload)

        assert response.status_code == 200
        data = response.json()

        assert "Churn_prediction" in data
        assert "Churn_probability" in data
        assert "Risk_level" in data
        assert "Recommended_action" in data

        assert isinstance(data["Churn_probability"], float)
        assert 0.0 <= data["Churn_probability"] <= 1.0
        assert data["Risk_level"] in {"LOW RISK", "MEDIUM RISK", "HIGH RISK"}
        assert (
            isinstance(data["Recommended_action"], str)
            and len(data["Recommended_action"]) > 0
        )


def test_predict_invalid_input_returns_422():
    """Verify /predict rejects bad category values and negative numbers with 422."""
    with TestClient(app) as client:
        bad_enum_payload = _valid_customer_payload()
        bad_enum_payload["Contract"] = "Weekly"
        assert client.post("/predict", json=bad_enum_payload).status_code == 422

        bad_numeric_payload = _valid_customer_payload()
        bad_numeric_payload["tenure"] = -3
        assert client.post("/predict", json=bad_numeric_payload).status_code == 422
