"""FastAPI inference service for Telco Customer Churn prediction."""

from enum import Enum
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predict import predict_churn


class GenderEnum(str, Enum):
    """Subscriber gender options."""

    Male = "Male"
    Female = "Female"


class PartnerEnum(str, Enum):
    """Partner status options."""

    Yes = "Yes"
    No = "No"


class DependentsEnum(str, Enum):
    """Dependents status options."""

    Yes = "Yes"
    No = "No"


class PhoneServiceEnum(str, Enum):
    """Phone service subscription options."""

    Yes = "Yes"
    No = "No"


class MultipleLinesEnum(str, Enum):
    """Multiple phone lines options."""

    Yes = "Yes"
    No = "No"
    no_phone_service = "No phone service"


class InternetServiceEnum(str, Enum):
    """Internet service type options."""

    DSL = "DSL"
    FiberOptic = "Fiber optic"
    No = "No"


class OnlineSecurityEnum(str, Enum):
    """Online security add-on options."""

    Yes = "Yes"
    No = "No"
    no_internet_service = "No internet service"


class OnlineBackupEnum(str, Enum):
    """Online backup add-on options."""

    Yes = "Yes"
    No = "No"
    no_internet_service = "No internet service"


class DeviceProtectionEnum(str, Enum):
    """Device protection add-on options."""

    Yes = "Yes"
    No = "No"
    no_internet_service = "No internet service"


class TechSupportEnum(str, Enum):
    """Tech support add-on options."""

    Yes = "Yes"
    No = "No"
    no_internet_service = "No internet service"


class StreamingTVEnum(str, Enum):
    """Streaming TV add-on options."""

    Yes = "Yes"
    No = "No"
    no_internet_service = "No internet service"


class StreamingMoviesEnum(str, Enum):
    """Streaming movies add-on options."""

    Yes = "Yes"
    No = "No"
    no_internet_service = "No internet service"


class ContractEnum(str, Enum):
    """Billing contract term options."""

    MonthToMonth = "Month-to-month"
    OneYear = "One year"
    TwoYear = "Two year"


class PaperlessBillingEnum(str, Enum):
    """Paperless billing preference options."""

    Yes = "Yes"
    No = "No"


class PaymentMethodEnum(str, Enum):
    """Payment method options."""

    ElectronicCheck = "Electronic check"
    MailedCheck = "Mailed check"
    BankTransfer = "Bank transfer (automatic)"
    CreditCard = "Credit card (automatic)"


class CustomerData(BaseModel):
    """Input schema for a single Telco subscriber."""

    gender: GenderEnum
    SeniorCitizen: Literal[0, 1]
    Partner: PartnerEnum
    Dependents: DependentsEnum
    tenure: int = Field(ge=0, description="Months with the company")
    PhoneService: PhoneServiceEnum
    MultipleLines: MultipleLinesEnum
    InternetService: InternetServiceEnum
    OnlineSecurity: OnlineSecurityEnum
    OnlineBackup: OnlineBackupEnum
    DeviceProtection: DeviceProtectionEnum
    TechSupport: TechSupportEnum
    StreamingTV: StreamingTVEnum
    StreamingMovies: StreamingMoviesEnum
    Contract: ContractEnum
    PaperlessBilling: PaperlessBillingEnum
    PaymentMethod: PaymentMethodEnum
    MonthlyCharges: float = Field(ge=0, description="Current monthly charge")
    TotalCharges: float = Field(ge=0, description="Cumulative billed charges")


app = FastAPI(
    title="Telco Churn Prediction API",
    description="Predicts subscriber churn probability, risk tier, and retention action.",
    version="1.0.0",
)


@app.get("/")
def get_api_status():
    """Return service name and online status."""
    return {"api_name": "Telco Churn Prediction API", "status": "online"}


@app.get("/health")
def get_api_health():
    """Return health check status."""
    return {"status": "healthy"}


@app.post("/predict")
def predict(customer_data: CustomerData):
    """Score a single subscriber record and return risk tier and retention action."""
    try:
        customer_data_dict = customer_data.model_dump()
        results = predict_churn(customer_data_dict)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "Churn_prediction": results["Churn_prediction"],
        "Churn_probability": round(float(results["Churn_probability"]), 3),
        "Risk_level": results["Risk_level"],
        "Recommended_action": results["Recommended_action"],
    }
