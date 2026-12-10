import pytest
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)

VALID = {"tenure": 12, "MonthlyCharges": 70.5}


def test_health_check():
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "model" in body


def test_predict_with_only_required_fields():
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in ("Churn", "No Churn")
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_level"] in ("Low", "Medium", "High")


def test_predict_with_all_fields():
    payload = {
        **VALID,
        "Contract": "Two year",
        "InternetService": "DSL",
        "PaymentMethod": "Credit card (automatic)",
        "TechSupport": "Yes",
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200


@pytest.mark.parametrize("payment", [
    "Electronic check", "Mailed check",
    "Bank transfer (automatic)", "Credit card (automatic)",
])
def test_every_payment_method_works(payment):
    r = client.post("/predict", json={**VALID, "PaymentMethod": payment})
    assert r.status_code == 200


def test_no_internet_service():
    r = client.post("/predict", json={**VALID, "InternetService": "No"})
    assert r.status_code == 200


@pytest.mark.parametrize("missing", ["tenure", "MonthlyCharges"])
def test_required_fields_are_enforced(missing):
    payload = {k: v for k, v in VALID.items() if k != missing}
    r = client.post("/predict", json=payload)
    assert r.status_code == 422


@pytest.mark.parametrize("bad", [
    {"tenure": -1},
    {"tenure": 100},
    {"MonthlyCharges": -5},
    {"MonthlyCharges": 999},
    {"Contract": "Weekly"},
    {"InternetService": "Satellite"},
    {"TechSupport": "Maybe"},
])
def test_invalid_values_are_rejected(bad):
    r = client.post("/predict", json={**VALID, **bad})
    assert r.status_code == 422


def test_same_input_gives_same_output():
    a = client.post("/predict", json=VALID).json()
    b = client.post("/predict", json=VALID).json()
    assert a == b