# AgentWeather 🌦️🤖
### Autonomous Multi-Metric Weather & Air Quality Forecasting System (New York)
*10Pearls SHINE Internship Program — Cohort 10 (Data Science Track)*

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Feature Store](https://img.shields.io/badge/Feature%20Store-Hopsworks%20v5-orange.svg)](https://www.hopsworks.ai/)
[![Multi--Agent](https://img.shields.io/badge/Multi--Agent-LangGraph-purple.svg)](https://langchain-ai.github.io/langgraph/)
[![LLM](https://img.shields.io/badge/LLM-Groq%20gpt--oss--120b-teal.svg)](https://groq.com/)
[![Dashboard](https://img.shields.io/badge/Dashboard-Live%20Streamlit-FF4B4B.svg)](https://agentweather1001.streamlit.app/)
[![Tests](https://img.shields.io/badge/Verification-7%2F7%20Suites%20Passing-brightgreen.svg)](test_pipeline.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

🌐 **Live Deployed Dashboard:** **[https://agentweather1001.streamlit.app/](https://agentweather1001.streamlit.app/)**  
📄 **Technical Report:** **[REPORT.md](REPORT.md)**

---

## 📌 Project Overview
**AgentWeather** is a production-hardened, serverless machine learning and LangGraph multi-agent system that forecasts **six weather and air-quality metrics 24 hours ahead** for **New York, USA (`40.7128° N, -74.0060° W`)**, with dashboards and audit ledgers synchronized to **Pakistan Standard Time (`PKT / Asia/Karachi`)**.

### Predicted Metrics (24-Hour Single Forecast + Hourly Trajectory Curve)
1. **Air Quality Index (US AQI)**
2. **Temperature (°C)**
3. **Precipitation (mm) & Rain Probability (%)**
4. **Relative Humidity (%)**
5. **UV Solar Index**
6. **Wind Speed (m/s) & Wind Direction (°)**

---

## 🏗️ End-to-End Architecture

```mermaid
flowchart LR
    A["OpenWeather + AQICN + Open-Meteo APIs"] --> B["feature_pipeline.py\nUTC Floor, Hourly Mean, Range Check, Tiered Imputation"]
    B --> C["Hopsworks Feature Store v5\n(17,533+ Clean Hourly Rows)"]
    C --> D["training_pipeline.py\nOne Model Per Metric (3 Families vs Naive)"]
    D --> E["Hopsworks Model Registry\n(6 Champion Models + Report)"]
    E --> F["LangGraph Multi-Agent Pipeline (graph.py)"]
    F --> G["Forecast Agent\n24h KPI + Hourly Curve"]
    G --> H["Alert Agent\n6-Metric Deterministic Hazards"]
    H --> I["Weather Report Agent\nGroq LLM + Safe Fallback"]
    I --> J["Drift Agent\nKS Data Drift + 24h Residual Drift"]
    J -->|"Drift Breach (>12h Cooldown)"| D
    J --> K["Streamlit Cloud Dashboard (app.py)\nEDA, SHAP, Peak Validation & Cloud Logs"]
```

---

## 🏆 One-Model-Per-Metric Tournament vs 24-Hour Naive Baseline
Each metric independently trains **Statistical (`SARIMAX`)**, **Classical ML (`RidgeCV`, `RandomForestRegressor`)**, and **Deep Learning (`PyTorch LSTM`)** models on a strict **70% Train / 15% Validation / 15% Out-of-Sample Test** chronological split (`17,533` aligned hourly records, exact `T+24h` timestamp alignment, **imputed target rows excluded**):

| Metric | Champion Model | Naive Val RMSE | Champion Val RMSE | Val R² | Test RMSE (Champ / Naive) | Improvement |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Precipitation** | Classical RidgeCV | 1.136 | **0.810** | -0.012 | **0.779** / 1.094 | **+28.7%** |
| **Wind Speed** | Deep Learning LSTM | 1.516 | **1.170** | 0.166 | **1.332** / 1.588 | **+22.8%** |
| **Humidity** | Deep Learning LSTM | 19.856 | **16.048** | 0.401 | **12.610** / 15.103 | **+19.2%** |
| **AQI** | Deep Learning LSTM | 21.751 | **17.618** | 0.441 | **12.676** / 17.359 | **+19.0%** |
| **UV Index** | Classical Random Forest | 1.159 | **1.015** | 0.818 | **0.608** / 0.685 | **+12.4%** |
| **Temperature** | Classical RidgeCV | 3.619 | **3.275** | 0.699 | **2.960** / 3.197 | **+9.5%** |

---

## 🧪 Data Reliability, Tiered Imputation & Peak Validation
- **Alignment & Validation (`feature_pipeline.py`):** Converts all timestamps to UTC (`floor("h")`), averages multiple readings inside each hour, validates physical sensor bounds before storage, and reindexes onto a continuous 1-hour UTC grid to catch missing hours.
- **Tiered Gap-Filling + `is_imputed` Flags:**
  - `1–3 hours`: Linear interpolation (**log-scale `log1p/expm1` for AQI**, **circular `sin/cos` for wind direction**).
  - `4–24 hours`: Strictly causal **same hour yesterday (`shift(24)`)**.
  - `> 24 hours`: Left unfilled and excluded from training; **imputed targets are never used for training or evaluation**.
- **Mask-and-Impute Peak Validation (`validate_imputation_quality`):**
  - `1–3h` AQI Log-Scale: **RMSE `7.843`**, **MAE `5.512`**, **R² `0.967`** (`Temperature RMSE = 0.641°C`).
  - High-AQI Alert Episodes (`true >= 140`, `n = 24`): **Peak RMSE `11.188`**, **Mean Bias `-10.263`**, **Near-Alert Recall (`>= 125`) `100.0%`**, **Strict `>= 140` Recall `54.2%`** — demonstrating why multi-source Open-Meteo fallback is prioritized and imputed targets are excluded.

---

## 🤖 Multi-Agent System, MLOps & Security
- **LangGraph Orchestration (`graph.py`, `state.py`):**
  - **`forecast_agent.py`:** Cold-start syncs champions from Hopsworks Model Registry, outputs 24h KPIs + hourly diurnal curve.
  - **`alert_agent.py`:** Evaluates deterministic safety thresholds across all 6 metrics for *General Public*, *Sensitive Groups*, and *Outdoor Workers*.
  - **`weather_report_agent.py`:** Generates broadcast-style reports via Groq (`openai/gpt-oss-120b`) with HTML sanitization, retry caps, and deterministic template fallback.
  - **`drift_agent.py`:** Monitors Data Drift (KS-test against rolling 30-day seasonal baseline) and Model Residual Drift (18–30h lagged Forecast Ledger predictions vs observed actuals) with a persistent 12-hour retraining cooldown.
- **Cloud & Local Observability (`utils.py`):** Logs `forecast_ledger`, `agent_calls`, `failure_log`, and `drift_log` locally (PKT) and flushes to Hopsworks (`agent_observability_logs`) so the Streamlit dashboard displays both local and automated GitHub Actions runs.
- **Automated CI/CD (`.github/workflows/`):**
  - `feature_pipeline.yml`: Hourly (`0 * * * *`) ingestion + LangGraph agent cycle + drift-triggered retrain.
  - `training_pipeline.yml`: Daily (`0 19 * * *` / `00:00 PKT`) + manual `workflow_dispatch` 3-family tournament training.

---

## 📁 Repository Structure
| File | Responsibility |
| :--- | :--- |
| `feature_pipeline.py` | Ingestion, UTC alignment, range/missing-hour checks, tiered imputation & peak validation |
| `training_pipeline.py` | Per-metric 3-family training, timestamp-aligned `T+24h` targets, registry guard |
| `models_zoo.py` | Custom `SarimaxForecaster` and `PyTorchLSTMRegressor` wrappers |
| `graph.py` / `state.py` | LangGraph `StateGraph` orchestration & shared `AgentWeatherState` |
| `forecast_agent.py` | Champion model loading (local + Hopsworks MR) & 24h trajectory generation |
| `alert_agent.py` | Deterministic 6-metric hazard rules + optional Groq enrichment |
| `weather_report_agent.py` | Groq `openai/gpt-oss-120b` news briefing + deterministic fallback |
| `drift_agent.py` | KS data drift + 24h residual model drift + 12h cooldown guard |
| `eda.py` / `explainability.py` | 2-year descriptive EDA & Global/Local SHAP attributions |
| `app.py` | 4-tab Streamlit production dashboard + Verification & Simulation Lab |
| `utils.py` | API connectors (180-day chunked Open-Meteo, OpenWeather, AQICN), Hopsworks sync, error sanitization |
| `test_pipeline.py` | 7-suite end-to-end verification suite |

---

## 🚀 Quickstart & Verification
```bash
git clone https://github.com/SMArham/AgentWeather.git
cd AgentWeather
pip install -r requirements.txt

# Configure .env or Streamlit/GitHub secrets:
# OPENWEATHER_API_KEY, AQICN_API_TOKEN, HOPSWORKS_API_KEY,
# HOPSWORKS_PROJECT_NAME, HOPSWORKS_HOST, GROQ_API_KEY, LANGSMITH_API_KEY

python feature_pipeline.py
python training_pipeline.py
python test_pipeline.py        # Runs all 7 verification suites
streamlit run app.py
```

---

## 👨‍💻 Author
**Syed Muhammad Arham** (`syedmuhammadarham`) — 10Pearls SHINE Internship Cohort 10
