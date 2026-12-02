# AgentWeather 🌦️🤖
### Autonomous Multi-Metric Weather & Air Quality Forecasting System (New York)
*10Pearls SHINE Internship Program — Cohort 10 (Data Science Track)*

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Feature Store](https://img.shields.io/badge/Feature%20Store-Hopsworks-orange.svg)](https://www.hopsworks.ai/)
[![Multi--Agent](https://img.shields.io/badge/Multi--Agent-LangGraph-purple.svg)](https://langchain-ai.github.io/langgraph/)
[![Dashboard](https://img.shields.io/badge/Dashboard-Live%20Streamlit-FF4B4B.svg)](https://agentweather1001.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

🌐 **Live Deployed Dashboard:** **[https://agentweather1001.streamlit.app/](https://agentweather1001.streamlit.app/)**

---

## 📌 Project Overview
**AgentWeather** is an end-to-end serverless machine learning and LangGraph multi-agent system predicting **six weather and air-quality metrics** 24 hours ahead for **New York, USA (`40.7128° N, -74.0060° W`)**, with dashboard displays and audit logs synchronized to **Pakistan Standard Time (`PKT / Asia/Karachi`)**.

### Predicted Metrics (24-Hour Horizon)
1. **Air Quality Index (AQI)**
2. **Temperature (°C)**
3. **Precipitation (mm & Rain Probability %)**
4. **Relative Humidity (%)**
5. **UV Solar Index**
6. **Wind (Speed m/s & Direction °)**

---

## 🏆 3-Family Model Tournament vs 24-Hour Naive Baseline
Evaluated on a strict **70% Train / 15% Validation / 15% Out-of-Sample Test** chronological split across **2 years (17,526+ hourly records)** from Open-Meteo:

| Metric | Champion Model | Naive Baseline (RMSE) | Champion (RMSE) | Improvement |
| :--- | :--- | :---: | :---: | :---: |
| **Precipitation** | Classical RidgeCV | 1.126 | **0.811** | **+28.0%** |
| **Wind Speed** | Deep Learning LSTM | 1.511 | **1.183** | **+21.7%** |
| **Humidity** | Deep Learning LSTM | 19.914 | **16.173** | **+18.8%** |
| **AQI** | Deep Learning LSTM | 21.726 | **17.650** | **+18.8%** |
| **UV Index** | Classical Random Forest | 1.168 | **1.016** | **+13.0%** |
| **Temperature** | Classical RidgeCV | 3.651 | **3.291** | **+9.9%** |

---

## 🏗️ System Architecture
- **Data Ingestion (`feature_pipeline.py`, `utils.py`):** OpenWeather, AQICN, and Open-Meteo (2-year backfill + live API), strictly causal `ffill` imputation (zero future leakage), cyclical time & seasonal encodings (`sin_hour`, `cos_hour`, `sin_month`, `cos_month`), Wind $U/V$ vectors, and `1h/3h/24h` lag features synced to **Hopsworks Feature Store (`Agent_Weather1`)**.
- **Model Training & Registry (`training_pipeline.py`, `models_zoo.py`):** Trains Statistical (`SARIMAX`), Classical ML (`RidgeCV`, `RandomForest`), and Deep Learning (`PyTorch LSTM`) per metric with replacement guard in Hopsworks Model Registry.
- **LangGraph Multi-Agent Layer (`graph.py`):** `Forecast Agent ➔ Alert Agent ➔ Weather Report Agent (Groq openai/gpt-oss-120b + fallback) ➔ Drift Agent (KS-Test + Model Residual Drift)`.
- **Explainability & Dashboard (`explainability.py`, `eda.py`, `app.py`):** Plotly UI, Global/Local SHAP attributions, EDA, and Audit Logs (`forecast_ledger.jsonl`, `agent_calls.jsonl`, `failure_log.jsonl`, `drift_log.jsonl`).
- **CI/CD Automation (`.github/workflows/`):** Hourly ingestion + agent cycle (`feature_pipeline.yml`) and daily + drift-triggered training (`training_pipeline.yml`).

---

## 🚀 Quickstart
```bash
pip install -r requirements.txt
python feature_pipeline.py
python training_pipeline.py
python test_pipeline.py
streamlit run app.py
```

---

## 👨‍💻 Author
**Syed Muhammad Arham** (`syedmuhammadarham`) — 10Pearls SHINE Internship Cohort 10
