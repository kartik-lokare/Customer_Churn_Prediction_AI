<div align="center">

# 📉 Customer Churn Prediction

### End-to-end Machine Learning project — from data cleaning to a containerized, cloud-deployed web app

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=white)](https://customer-churn-prediction-ai-1.onrender.com)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Logistic%20Regression-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

**[🚀 Try the Live App](https://customer-churn-prediction-ai-1.onrender.com)**

</div>

---

## 📌 Overview

This project predicts whether a **telecom customer is likely to churn** (cancel their subscription) from just a handful of account details: tenure, monthly charges, contract type, internet service, payment method and tech support.

It covers the **complete ML lifecycle**, not just model training:

1. **Data cleaning & feature engineering** on the Telco Customer Churn dataset
2. **Model comparison & hyperparameter tuning** (Logistic Regression, Random Forest, Decision Tree, KNN, SVM, XGBoost)
3. **Serialization** of the best model (Logistic Regression) with `pickle`
4. **REST API** built with FastAPI to serve predictions
5. **Interactive web UI** built with Streamlit
6. **Containerization** with Docker & Docker Compose
7. **Cloud deployment** on Render as two independent services (frontend + backend)


---

## ✨ Features

- 🔮 Instant churn prediction with a probability score and a **Low / Medium / High** risk level
- ⚡ Decoupled **microservice-style architecture** (UI ↔ REST API)
- 🎯 Only **6 inputs** — 2 required, 4 with sensible defaults
- 🧩 The remaining model features are filled automatically with the most common dataset values
- ✅ Request validation with **Pydantic**
- 🩺 Health-check endpoint (`GET /`) for monitoring
- 📖 Auto-generated, interactive API docs (Swagger UI at `/docs`)
- 🐳 One-command local setup using Docker Compose
- ☁️ Push to GitHub → Render builds & deploys

---

## 🏗️ Architecture

```mermaid
flowchart LR
    U([👤 User]) -->|Browser| F[Streamlit Frontend<br/>:8501]
    F -->|POST /predict<br/>JSON| B[FastAPI Backend<br/>:8000]
    B -->|loads at startup| M[(Logistic Regression<br/>model .pkl)]
    B -->|prediction + probability| F
    F -->|Displays churn risk| U
```

| Service      | Tech                       | Responsibility                                                 |
| ------------ | -------------------------- | -------------------------------------------------------------- |
| **Frontend** | Streamlit, Requests        | Collects user input, calls the API, shows the result           |
| **Backend**  | FastAPI, Pydantic, Uvicorn | Validates input, builds features, runs the model, returns JSON |
| **Model**    | scikit-learn               | Logistic Regression trained on 23 encoded features             |

---

## 🧠 Machine Learning Workflow

**Dataset:** [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) — 7,043 customers × 21 columns.

### 1. Data Cleaning
- Converted `TotalCharges` to numeric and filled the blank values with `0`
- Dropped the `customerID` column
- Mapped the target `Churn` to `1` (Yes) / `0` (No)

### 2. Feature Engineering
- **Label encoding** for binary / service columns (`gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `PaperlessBilling`)
- **One-hot encoding** (`drop_first=True`) for `PaymentMethod`, `Contract`, `InternetService`
- **Standard scaling** of `tenure`, `MonthlyCharges` and `TotalCharges`

### 3. Model Comparison

Six classifiers were trained on an 80% / 20% split (`random_state=42`) and compared by accuracy:

| Model                          | Accuracy (test) |
| ------------------------------ | :-------------: |
| **Logistic Regression** ✅     |    **~0.82**    |
| Random Forest                  |     **~0.80**   |
| Decision Tree                  |     **~0.72**   |
| K-Nearest Neighbors            |     **~0.78**   |
| SVM                            |     **~0.81**   |
| XGBoost                        |     **~0.78**   |

<!-- Fill in the "—" cells with the accuracy values printed in your notebook. -->

**Logistic Regression** was selected for deployment: it is fast, lightweight and easy to interpret.

### 4. App Inputs (6 features)

The web app asks for only the most influential churn drivers:

| Feature           | Type         | Default            | Description                                                                           |
| ----------------- | ------------ | ------------------ | ------------------------------------------------------------------------------------- |
| `tenure`          | **Required** | —                  | Months the customer has been with the company (0–72)                                  |
| `MonthlyCharges`  | **Required** | —                  | Current monthly bill in $ (0–200)                                                     |
| `Contract`        | Optional     | `Month-to-month`   | Month-to-month / One year / Two year                                                  |
| `InternetService` | Optional     | `Fiber optic`      | DSL / Fiber optic / No                                                                |
| `PaymentMethod`   | Optional     | `Electronic check` | Electronic check / Mailed check / Bank transfer (automatic) / Credit card (automatic) |
| `TechSupport`     | Optional     | `No`               | Yes / No                                                                              |

The other model features (gender, partner, dependents, streaming services, etc.) are filled with the **most common value** in the dataset, and `TotalCharges` is estimated as `tenure × MonthlyCharges`. If `InternetService` is `No`, the internet add-on services are automatically set to *No internet service*.

> 💡 This is a fast **risk estimator** built on a small number of inputs, not a guaranteed prediction for an individual customer. See [Future Improvements](#-future-improvements).

---

## 🛠️ Tech Stack

| Category      | Tools                                                     |
| ------------- | --------------------------------------------------------- |
| **Language**  | Python 3.12                                               |
| **Data & ML** | Pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn |
| **Backend**   | FastAPI, Uvicorn, Pydantic                                |
| **Frontend**  | Streamlit, Requests                                       |
| **DevOps**    | Docker, Docker Compose, Git & GitHub                      |
| **Cloud**     | Render                                                    |

---

## 📂 Project Structure

```
Customer_Churn_Prediction_AI/
│
├── backend/
│   ├── main.py                              # FastAPI application
│   ├── logistic_regression_model_82.pkl     # Trained model
│   ├── requirements.txt
│   └── Dockerfile
│
├── frontend/
│   ├── app.py                               # Streamlit UI
│   ├── requirements.txt
│   └── Dockerfile
│
├── notebook/
│   └── Customer_Churn_Predection.ipynb      # EDA, preprocessing & model training
│
├── docker-compose.yml                       # Run both services locally
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

### Option 1 — Docker Compose (recommended)

**Prerequisites:** [Docker](https://docs.docker.com/get-docker/) & Docker Compose

```bash
# 1. Clone the repository
git clone https://github.com/kartik-lokare/Customer_Churn_Prediction_AI.git
cd Customer_Churn_Prediction_AI

# 2. Build and start both services
docker compose up --build
```

| Service       | URL                        |
| ------------- | -------------------------- |
| Streamlit app | http://localhost:8501      |
| API           | http://localhost:8000      |
| API docs      | http://localhost:8000/docs |

Stop everything with `docker compose down`.

### Option 2 — Run without Docker

```bash
# Backend
cd backend
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

```bash
# Frontend (in a new terminal)
cd frontend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The frontend reads the API address from the `API_URL` environment variable (default: `http://127.0.0.1:8000/predict`).

---

## 🔌 API Reference

### `GET /`
Checks that the service is up and the model is loaded.

```json
{ "status": "ok", "model": "LogisticRegression", "scaler_loaded": false }
```

### `POST /predict`
Returns the churn prediction. `tenure` and `MonthlyCharges` are **required**; the rest are optional.

**Request body**

```json
{
  "tenure": 12,
  "MonthlyCharges": 70.5,
  "Contract": "Month-to-month",
  "InternetService": "Fiber optic",
  "PaymentMethod": "Electronic check",
  "TechSupport": "No"
}
```

**Response**

```json
{
  "prediction": "Churn",
  "churn_probability": 0.6342,
  "risk_level": "Medium"
}
```

Risk levels: **Low** (< 40%), **Medium** (40–70%), **High** (≥ 70%).

**cURL example**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"tenure":12,"MonthlyCharges":70.5}'
```

> Interactive documentation is available at `/docs` (Swagger UI) when the API is running.

---

## ☁️ Deployment (Render)

The project is deployed as **two separate Docker web services** on [Render](https://render.com), both built directly from this GitHub repository:

| Service      | Root Directory | Runtime | Key Environment Variable                    |
| ------------ | -------------- | ------- | ------------------------------------------- |
| **Backend**  | `backend`      | Docker  | `PORT` (provided by Render)                 |
| **Frontend** | `frontend`     | Docker  | `API_URL` = public backend URL + `/predict` |

Every `git push` to the main branch triggers an automatic rebuild and redeploy.

🔗 **Live app:** https://customer-churn-prediction-ai-1.onrender.com

---

## 📸 Screenshots

<p align="center">
  <img src="screenshots/app-home.png" width="45%" alt="Home page">
  <img src="screenshots/app-prediction.png" width="45%" alt="Prediction result">
</p>

---

## 🔮 Future Improvements

- [ ] Save the fitted `StandardScaler` alongside the model so scaling at inference matches training exactly
- [ ] Wrap preprocessing + model in a single scikit-learn `Pipeline` to avoid train/serve skew
- [ ] Handle class imbalance (SMOTE / class weights) and evaluate with precision, recall and ROC-AUC
- [ ] Add more input features to improve accuracy
- [ ] Add unit tests (`pytest`) and a CI pipeline with GitHub Actions
- [ ] Experiment tracking & model versioning with MLflow
- [ ] Model monitoring and data-drift detection

---

## 🤝 Contributing

Contributions, issues and feature requests are welcome! Feel free to open an [issue](../../issues) or submit a pull request.

---

## 👤 Author

**Kartik Lokare**

- 💼 LinkedIn: [linkedin.com/in/kartik-lokare](https://www.linkedin.com/in/kartik-lokare)
- 🐙 GitHub: [@kartik-lokare](https://github.com/kartik-lokare)
- 📧 Email: kartiklokare8@gmail.com

---

<div align="center">

⭐ If you found this project useful, please consider giving it a star!

</div>
