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
**AgentWeather** is an industry-standard, serverless machine learning and LangGraph multi-agent system that forecasts **six weather and air-quality metrics 24 hours ahead** for **New York, USA (`40.7128° N, -74.0060° W`)**, with New York local solar physics, `±1×RMSE` uncertainty bands, and dashboards/audit ledgers synchronized to **Pakistan Standard Time (`PKT / Asia/Karachi`)**.

### Predicted Metrics (24-Hour Single Forecast + NY-Local Hourly Curve)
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
    B --> C["Hopsworks Feature Store v5\n(17,536+ Clean Hourly Rows)"]
    C --> D["training_pipeline.py\nOne Model Per Metric (3 Families vs Naive)"]
    D --> E["Hopsworks Model Registry\n(0.5% Improvement Gate + Atomic Sync)"]
    E --> F["LangGraph StateGraph (graph.py)"]
    F --> G["Forecast Agent\n24h KPI + NY Solar Curve + +/-RMSE Bands"]
    G --> H["Alert Agent\n6-Metric Hazards + SHAP Drivers + LLM Summary"]
    H -->|"Alerts or Daily Briefing"| I["Weather Report Agent\nGroq gpt-oss-120b + Safe Fallback"]
    H -->|"Quiet Hourly Run"| J["Carry Forward Briefing"]
    I --> K["Drift Agent\nKS Drift + Rolling 24h Residual Drift + Team Alert"]
    J --> K
    K -->|"Drift Breach (>12h Cooldown)"| D
    K --> L["Streamlit Cloud Dashboard (app.py)\n2y EDA, ACF, Exact SHAP & Cloud Logs"]
```

---

## 🏆 One-Model-Per-Metric Tournament vs 24-Hour Naive Baseline
Each metric independently evaluates **Statistical (`SARIMAX`)**, **Classical ML (`RidgeCV`, `RandomForestRegressor`)**, and **Deep Learning (`6h Sequence PyTorch LSTM` with chronological early stopping)** on a strict **70% Train / 15% Validation / 15% Out-of-Sample Test** chronological split (`17,536` aligned hourly records, exact `T+24h` timestamp alignment, **imputed target rows excluded**):

| Metric | Champion Model | Naive Val RMSE | Champion Val RMSE | Val R² | Test RMSE (Champ / Naive) | Improvement |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Precipitation** | Classical RidgeCV | 1.138 | **0.813** | -0.012 | **0.776** / 1.092 | **+28.6%** |
| **Wind Speed** | Classical Random Forest | 1.518 | **1.184** | 0.147 | **1.325** / 1.587 | **+22.0%** |
| **Humidity** | Classical RidgeCV | 19.855 | **16.134** | 0.395 | **12.793** / 15.100 | **+18.7%** |
| **UV Index** | Deep Learning LSTM (6h Seq) | 1.157 | **0.970** | 0.833 | **0.615** / 0.686 | **+16.2%** |
| **AQI** | Classical RidgeCV | 21.747 | **18.569** | 0.378 | **12.273** / 17.360 | **+14.6%** |
| **Temperature** | Classical RidgeCV | 3.619 | **3.276** | 0.698 | **2.964** / 3.200 | **+9.5%** |

---

## 🧪 Data Reliability, Tiered Imputation & Peak Validation
- **Alignment & Validation (`feature_pipeline.py`):** Converts timestamps to UTC (`floor("h")`), averages multiple readings inside each hour, validates physical sensor bounds before storage, and reindexes onto a continuous 1-hour UTC grid to catch missing hours.
- **Tiered Gap-Filling + `is_imputed` Flags:**
  - `1–3 hours`: Linear interpolation (**log-scale `log1p/expm1` for AQI**, **circular `sin/cos` for wind direction**).
  - `4–24 hours`: Strictly causal **same hour yesterday (`shift(24)`)**.
  - `> 24 hours`: Left unfilled and excluded from training; **imputed targets are never used for training or evaluation**.
- **Mask-and-Impute Peak Validation (`validate_imputation_quality`):**
  - `1–3h` AQI Log-Scale: **RMSE `7.843`**, **MAE `5.512`**, **R² `0.967`** (`Temperature RMSE = 0.641°C`).
  - High-AQI Alert Episodes (`true >= 140`, `n = 24`): **Peak RMSE `11.188`**, **Mean Bias `-10.263`**, **Near-Alert Recall (`>= 125`) `100.0%`**, **Strict `>= 140` Recall `54.2%`** — demonstrating why multi-source Open-Meteo fallback is prioritized and imputed targets are excluded.

---

## 🤖 Multi-Agent System, Exact SHAP & MLOps Automation
- **Conditional LangGraph Routing (`graph.py`, `state.py`):**
  - **`forecast_agent.py`:** Cold-start syncs champions from Hopsworks Model Registry, auto-refreshes stale caches (>90m), computes NY-local solar trajectory curves, and attaches `±1×RMSE` uncertainty bands.
  - **`alert_agent.py`:** Evaluates deterministic 6-metric hazard rules, attaches top local SHAP feature drivers (`drivers`), and surfaces Groq `openai/gpt-oss-120b` public-safety summaries (`alert_summary`).
  - **`weather_report_agent.py`:** Runs conditionally when alerts fire or during daily briefing hours, generating sanitized Markdown weather broadcasts with deterministic fallback.
  - **`drift_agent.py`:** Monitors KS Data Drift across 5 continuous metrics and rolling 24h Forecast Ledger residual drift (`val_rmse` ratio) with `TEAM_WEBHOOK_URL` alerts and a simulation-isolated 12h retraining cooldown.
- **Family-Native SHAP (`explainability.py`):** Uses `shap.LinearExplainer` for Ridge pipelines, `shap.GradientExplainer` over `(batch, seq_len, F)` tensors for PyTorch LSTM, `shap.TreeExplainer` for Random Forest, and exact linear PCA weights for SARIMAX.
- **Full 2-Year EDA (`eda.py`):** Summary statistics, correlation matrix, 2-year distributions, NY-local 6-metric diurnal profiles, 12-month seasonal curves, and temporal ACF (`1h..48h`) lag diagnostics.
- **CI/CD Pipelines (`.github/workflows/`):**
  - `feature_pipeline.yml`: Hourly (`0 * * * *`) ingestion + conditional LangGraph cycle with `actions/cache@v4` and concurrency locks.
  - `training_pipeline.yml`: Daily (`0 19 * * *` / `00:00 PKT`) + drift-triggered 3-family training with 0.5% Hopsworks quota protection.
  - `ci_tests.yml`: Automated syntax & 7-suite pipeline verification on every push/PR to `main`.

---

## 📁 Repository Structure
| File | Responsibility |
| :--- | :--- |
| `feature_pipeline.py` | Ingestion, UTC alignment, range/missing-hour checks, tiered imputation & peak validation |
| `training_pipeline.py` | Atomic per-metric 3-family training, timestamp-aligned `T+24h` targets, 0.5% MR gate |
| `models_zoo.py` | 4-season `SarimaxForecaster` & 6h sliding-sequence `PyTorchLSTMRegressor` (early stopping) |
| `graph.py` / `state.py` | Conditional LangGraph `StateGraph` orchestration & shared `AgentWeatherState` |
| `forecast_agent.py` | Champion sync, auto-freshness, NY-local solar trajectory & `±RMSE` uncertainty bands |
| `alert_agent.py` | Deterministic 6-metric hazard rules + SHAP drivers + Groq safety summary |
| `weather_report_agent.py` | Groq `openai/gpt-oss-120b` news briefing + deterministic fallback |
| `drift_agent.py` | 5-metric KS data drift + rolling 24h residual model drift + team webhook & 12h cooldown |
| `eda.py` / `explainability.py` | 2-year EDA (diurnal, seasonal, ACF) & family-native Global/Local SHAP |
| `app.py` | 4-tab Streamlit production dashboard + Verification & Simulation Lab |
| `utils.py` | 180-day chunked Open-Meteo, OpenWeather, AQICN, timeout-safe Hopsworks sync & sanitization |
| `test_pipeline.py` | 7-suite end-to-end verification suite |

---

## 🚀 Quickstart & Verification
```bash
git clone https://github.com/SMArham/AgentWeather.git
cd AgentWeather
pip install -r requirements.txt

# Configure .env or Streamlit/GitHub secrets:
# Required: HOPSWORKS_API_KEY, HOPSWORKS_PROJECT_NAME, HOPSWORKS_HOST,
#           OPENWEATHER_API_KEY, AQICN_API_TOKEN, GROQ_API_KEY
# Optional: LANGSMITH_API_KEY, TEAM_WEBHOOK_URL

python feature_pipeline.py
python training_pipeline.py
python test_pipeline.py        # Runs all 7 verification suites
streamlit run app.py
```

---

## 👨‍💻 Author
**Syed Muhammad Arham** (`syedmuhammadarham`) — 10Pearls SHINE Internship Cohort 10
