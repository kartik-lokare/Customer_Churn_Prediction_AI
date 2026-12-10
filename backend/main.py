"""
Customer Churn Prediction - FastAPI backend

Run:  uvicorn main:app --reload
Docs: http://127.0.0.1:8000/docs

The API takes only 6 important inputs. Everything else the model needs is
filled with the most common value from the Telco dataset.

  Compulsory (no default): tenure, MonthlyCharges
  Optional (have defaults): Contract, InternetService, PaymentMethod, TechSupport
"""

import os
import pickle
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = os.getenv("MODEL_PATH", "logistic_regression_model_82.pkl")
SCALER_PATH = os.getenv("SCALER_PATH", "scaler.pkl")  # optional, see README note

# Fallback StandardScaler stats (Telco dataset, TotalCharges blanks filled with 0).
# Only used if scaler.pkl is not found next to this file.
FALLBACK_SCALE = {
    "tenure": (32.3711, 24.5595),
    "MonthlyCharges": (64.7617, 30.0900),
    "TotalCharges": (2279.7343, 2266.7945),
}

# Column order the notebook's model was trained on (used if the pickle
# does not carry feature_names_in_).
FALLBACK_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
    "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "PaperlessBilling",
    "MonthlyCharges", "TotalCharges",
    "PaymentMethod_Credit card (automatic)", "PaymentMethod_Electronic check",
    "PaymentMethod_Mailed check", "Contract_One year", "Contract_Two year",
    "InternetService_Fiber optic", "InternetService_No",
]

# Defaults for the features that are NOT asked from the user
# (LabelEncoder codes: alphabetical, e.g. No=0 / Yes=1,
#  "No"=0 / "No internet service"=1 / "Yes"=2).
HIDDEN_DEFAULTS = {
    "gender": 1,            # Male
    "SeniorCitizen": 0,
    "Partner": 0,
    "Dependents": 0,
    "PhoneService": 1,
    "MultipleLines": 0,     # No
    "OnlineSecurity": 0,
    "OnlineBackup": 0,
    "DeviceProtection": 0,
    "StreamingTV": 0,
    "StreamingMovies": 0,
    "PaperlessBilling": 1,
}
INTERNET_DEPENDENT = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]


# ----------------------------------------------------------------------------
# Load artifacts
# ----------------------------------------------------------------------------
def _load(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file '{MODEL_PATH}' not found. Put it next to main.py "
        "or set the MODEL_PATH environment variable."
    )

model = _load(MODEL_PATH)
scaler = _load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None
FEATURES = list(getattr(model, "feature_names_in_", FALLBACK_FEATURES))


# ----------------------------------------------------------------------------
# Schemas
# ----------------------------------------------------------------------------
class ChurnInput(BaseModel):
    # --- compulsory ---------------------------------------------------------
    tenure: int = Field(..., ge=0, le=72, description="Months with the company (required)")
    MonthlyCharges: float = Field(..., ge=0, le=200, description="Monthly bill in $ (required)")

    # --- optional (defaults) ------------------------------------------------
    Contract: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    InternetService: Literal["DSL", "Fiber optic", "No"] = "Fiber optic"
    PaymentMethod: Literal[
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)",
    ] = "Electronic check"
    TechSupport: Literal["Yes", "No"] = "No"


class ChurnOutput(BaseModel):
    prediction: Literal["Churn", "No Churn"]
    churn_probability: float
    risk_level: Literal["Low", "Medium", "High"]


# ----------------------------------------------------------------------------
# Feature building
# ----------------------------------------------------------------------------
def build_features(data: ChurnInput) -> pd.DataFrame:
    row = dict(HIDDEN_DEFAULTS)

    # Total charges is not asked; estimate it from tenure x monthly bill
    total_charges = data.tenure * data.MonthlyCharges

    # Internet-dependent services: "No internet service" is code 1
    if data.InternetService == "No":
        for col in INTERNET_DEPENDENT:
            row[col] = 1
        row["TechSupport"] = 1
    else:
        row["TechSupport"] = 2 if data.TechSupport == "Yes" else 0

    # Scale the 3 numeric columns exactly like the notebook did
    nums = pd.DataFrame(
        [[data.tenure, data.MonthlyCharges, total_charges]],
        columns=["tenure", "MonthlyCharges", "TotalCharges"],
    )
    if scaler is not None:
        scaled = scaler.transform(nums)[0]
        row.update(dict(zip(nums.columns, scaled)))
    else:
        for col in nums.columns:
            mean, std = FALLBACK_SCALE[col]
            row[col] = (float(nums[col].iloc[0]) - mean) / std

    # One-hot columns (drop_first=True in the notebook)
    row["Contract_One year"] = int(data.Contract == "One year")
    row["Contract_Two year"] = int(data.Contract == "Two year")
    row["InternetService_Fiber optic"] = int(data.InternetService == "Fiber optic")
    row["InternetService_No"] = int(data.InternetService == "No")
    row["PaymentMethod_Credit card (automatic)"] = int(data.PaymentMethod == "Credit card (automatic)")
    row["PaymentMethod_Electronic check"] = int(data.PaymentMethod == "Electronic check")
    row["PaymentMethod_Mailed check"] = int(data.PaymentMethod == "Mailed check")
    # "Bank transfer (automatic)" is the dropped baseline -> all three are 0

    return pd.DataFrame([row]).reindex(columns=FEATURES, fill_value=0)


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------
app = FastAPI(title="Customer Churn Prediction API", version="1.0")


@app.get("/")
def health():
    return {"status": "ok", "model": type(model).__name__, "scaler_loaded": scaler is not None}


@app.post("/predict", response_model=ChurnOutput)
def predict(data: ChurnInput):
    try:
        X = build_features(data)
        prob = float(model.predict_proba(X)[0][1])
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    return ChurnOutput(
        prediction="Churn" if prob >= 0.5 else "No Churn",
        churn_probability=round(prob, 4),
        risk_level="High" if prob >= 0.7 else "Medium" if prob >= 0.4 else "Low",
    )