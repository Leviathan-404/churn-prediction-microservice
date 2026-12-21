from pathlib import Path
from typing import Any

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PIPELINE_PATH = PROJECT_ROOT / "models" / "churn_pipeline.pkl"


def load_pipeline(pipeline_path: Path = DEFAULT_PIPELINE_PATH):
    """Load the serialized end-to-end churn pipeline from disk."""
    path = Path(pipeline_path)
    if not path.exists():
        raise FileNotFoundError(f"Pipeline artifact not found at: {path}")
    return joblib.load(path)


def prepare_input(customer_data: dict[str, Any]):
    """Convert a single customer dictionary into a DataFrame with cleaned types."""
    df = pd.DataFrame([customer_data])
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


def get_risk_level(probability: float):
    """Classify churn probability into a business risk tier."""
    if probability >= 0.65:
        return "HIGH RISK"
    if probability >= 0.30:
        return "MEDIUM RISK"
    return "LOW RISK"


def get_recommendation(risk_level: str):
    """Return retention guidance corresponding to the risk tier."""
    if risk_level == "HIGH RISK":
        return (
            "Immediate proactive outreach required. "
            "Offer a 12-month contract lock in with a 15% discount or premium tech support."
        )
    if risk_level == "MEDIUM RISK":
        return (
            "Target for engagement enhancement. "
            "Encourage enrollment in automatic payments and offer free trials of add-on services."
        )
    return (
        "Maintain standard workflow. "
        "Candidate for referral incentives and plan upgrade promotions."
    )


def predict_churn(
    customer_data: dict[str, Any],
    pipeline: Any = None,
    pipeline_path: Path = DEFAULT_PIPELINE_PATH,
):
    """Predict churn class, probability, risk level, and recommended action."""
    estimator = pipeline if pipeline is not None else load_pipeline(pipeline_path)

    df = prepare_input(customer_data)
    prediction = estimator.predict(df)
    probability = estimator.predict_proba(df)[0][1]
    risk_level = get_risk_level(float(probability))
    recom_action = get_recommendation(risk_level)

    return {
        "Churn_prediction": int(prediction[0]),
        "Churn_probability": float(probability),
        "Risk_level": risk_level,
        "Recommended_action": recom_action,
    }
