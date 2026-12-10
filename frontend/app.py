"""
Customer Churn Prediction - Streamlit frontend

Run (after starting the backend with `uvicorn main:app --reload`):
    streamlit run app.py
"""

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/predict")

st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="centered")
st.title("📉 Customer Churn Predictor")
st.caption("Fill in the two required fields. The rest have sensible defaults you can change.")

with st.form("churn_form"):
    st.subheader("Required")
    c1, c2 = st.columns(2)
    tenure = c1.number_input(
        "Tenure (months) *", min_value=0, max_value=72, value=None, step=1,
        placeholder="e.g. 12", help="How long the customer has been with the company (0-72).",
    )
    monthly = c2.number_input(
        "Monthly Charges ($) *", min_value=0.0, max_value=200.0, value=None, step=1.0,
        placeholder="e.g. 70.0", help="Customer's current monthly bill.",
    )

    st.subheader("Optional (defaults pre-selected)")
    c3, c4 = st.columns(2)
    contract = c3.selectbox("Contract", ["Month-to-month", "One year", "Two year"], index=0)
    internet = c4.selectbox("Internet Service", ["DSL", "Fiber optic", "No"], index=1)

    c5, c6 = st.columns(2)
    payment = c5.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        index=0,
    )
    tech_support = c6.selectbox("Tech Support", ["No", "Yes"], index=0)

    submitted = st.form_submit_button("Predict", use_container_width=True, type="primary")

if submitted:
    missing = [name for name, val in [("Tenure", tenure), ("Monthly Charges", monthly)] if val is None]
    if missing:
        st.error(f"Please enter: {', '.join(missing)}")
    else:
        payload = {
            "tenure": int(tenure),
            "MonthlyCharges": float(monthly),
            "Contract": contract,
            "InternetService": internet,
            "PaymentMethod": payment,
            "TechSupport": tech_support,
        }
        try:
            resp = requests.post(API_URL, json=payload, timeout=10)
            resp.raise_for_status()
            result = resp.json()
        except requests.exceptions.ConnectionError:
            st.error("Cannot reach the backend. Start it with: `uvicorn main:app --reload`")
        except requests.exceptions.RequestException as exc:
            st.error(f"API error: {exc}")
        else:
            prob = result["churn_probability"]
            risk = result["risk_level"]

            if result["prediction"] == "Churn":
                st.error(f"⚠️ This customer is likely to **churn** ({risk} risk)")
            else:
                st.success(f"✅ This customer is likely to **stay** ({risk} risk)")

            st.metric("Churn probability", f"{prob * 100:.1f}%")
            st.progress(min(max(prob, 0.0), 1.0))

            with st.expander("Inputs sent to the API"):
                st.json(payload)