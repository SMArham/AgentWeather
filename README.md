# AgentWeather 🌦️🤖
### Autonomous Multi-Metric Weather & Air Quality Forecasting System (New York)
*10Pearls SHINE Internship Program — Cohort 10 (Data Science Track)*

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Feature Store](https://img.shields.io/badge/Feature%20Store-Hopsworks%20v5-orange.svg)](https://www.hopsworks.ai/)
[![Multi--Agent](https://img.shields.io/badge/Multi--Agent-LangGraph-purple.svg)](https://langchain-ai.github.io/langgraph/)
[![LLM](https://img.shields.io/badge/LLM-Groq%20gpt--oss--120b-teal.svg)](https://groq.com/)
[![Dashboard](https://img.shields.io/badge/Dashboard-Live%20Streamlit-FF4B4B.svg)](https://agentweather1001.streamlit.app/)
[![Tests](https://img.shields.io/badge/Verification-8%2F8%20Suites%20Passing-brightgreen.svg)](test_pipeline.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

🌐 **Live Deployed Dashboard:** **[https://agentweather1001.streamlit.app/](https://agentweather1001.streamlit.app/)**  
📄 **Technical Report:** **[REPORT.md](REPORT.md)** · **[AgentWeather_Final_Report.docx](AgentWeather_Final_Report.docx)**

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
    B --> C["Hopsworks Feature Store v5\n(17,869+ Clean Hourly Rows + Bootstrap Cache)"]
    C --> D["training_pipeline.py\nOne Model Per Metric (4 Families / 6 Candidates)"]
    D --> E["Hopsworks Model Registry\n(0.5% Improvement Gate + Atomic Sync)"]
    E --> F["LangGraph StateGraph (Annotated Reducer)"]
    F --> G["Forecast Agent\n24h KPI + Schema Parity Check + +/-RMSE Bands"]
    G --> H["Alert Agent\n6-Metric Hazards + SHAP Drivers + LLM Summary"]
    H -->|"Alerts or Daily Briefing"| I["Weather Report Agent\nGroq gpt-oss-120b + Safe Fallback"]
    H -->|"Quiet Hourly Run"| J["Carry Forward Briefing"]
    H -->|"Parallel Fan-Out"| K["Drift Agent\nKS Drift + Rolling 24h Residual Drift + Webhook"]
    K -->|"Drift Breach (>12h Cooldown)"| D
    I --> L["Streamlit Cloud Dashboard (app.py)\nShared Cache, Waterfall/Beeswarm SHAP & 2y EDA"]
    J --> L
    K --> L
```

---

## 🏆 One-Model-Per-Metric Tournament vs 24-Hour Naive Baseline
Each metric independently evaluates **6 candidates across 4 Model Families** — **Statistical (`Contiguous 1h SARIMAX` with multi-season PCA)**, **Classical ML (`RidgeCV`, `RandomForestRegressor`, `HistGradientBoostingRegressor`)**, **Deep Learning (`24h Sequence PyTorch LSTM` with chronological early stopping)**, and **Hybrid Ensemble (`RidgeBoostingEnsemble`: 50% RidgeCV + 50% HistGradientBoosting)** — on a strict **70% Train / 15% Validation / 15% Out-of-Sample Test** chronological split (`17,869` hourly records, exact `T+24h` timestamp alignment, **imputed target rows excluded**). Generalization and statistical rigor add **3-fold `TimeSeriesSplit` CV**, **`Adjusted R²`**, **Overfit Fit Ratio (`Val/Train RMSE`)**, **Diebold-Mariano HAC tests (`h=24` lag, 5/6 strict `p < 0.05`, UV borderline `p = 0.0662`)**, **68%/95% PI calibration**, and 30 causal `RidgeCV` intermediate anchor models (`+1h/+3h/+6h/+12h/+18h` + `T+24h`):

| Metric | Champion Model | Naive Val RMSE | Champion Val RMSE | Val R² | Test RMSE (Champ / Naive) | Improvement | Fit Ratio | DM `p`-val / PI (68%/95%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Precipitation** | Statistical SARIMAX (1h) | 1.192 | **0.801** | 0.009 | **0.772** / 1.069 | **+29.4%** | `1.30x` | `0.0020` / `95.1% / 97.2%` |
| **Wind Speed** | Deep Learning LSTM (24h Seq) | 1.518 | **1.138** | 0.177 | **1.420** / 1.667 | **+25.0%** | `0.89x` | `0.0052` / `65.1% / 89.8%` |
| **Humidity** | Classical RidgeCV | 18.910 | **15.626** | 0.426 | **13.198** / 15.821 | **+17.3%** | `1.12x` | `0.0002` / `76.1% / 98.1%` |
| **AQI** | Ensemble (Ridge + HistGB) | 21.383 | **17.830** | 0.388 | **13.000** / 18.928 | **+16.7%** | `1.50x` | `< 1e-4` / `85.3% / 98.2%` |
| **UV Index** | Classical HistGradientBoosting | 1.140 | **0.965** | 0.836 | **0.571** / 0.631 | **+15.4%** | `1.81x` | `0.0662` / `92.9% / 97.6%` |
| **Temperature** | Ensemble (Ridge + HistGB) | 3.421 | **3.044** | 0.669 | **3.149** / 3.672 | **+11.0%** | `1.07x` | `0.0057` / `70.3% / 94.1%` |

---

## 🧪 Data Reliability, Tiered Imputation & Peak Validation
- **Alignment & Validation (`feature_pipeline.py`):** Converts timestamps to UTC (`floor("h")`), averages multiple readings inside each hour, validates physical sensor bounds and domain physics glitches (`aqi <= 0.0`, New York local nighttime `22:00..04:00` `uv_index > 1.0`) before storage, and reindexes onto a continuous 1-hour UTC grid to catch missing hours.
- **Tiered Gap-Filling + `is_imputed` Flags:**
  - `1–3 hours`: Linear interpolation (**log-scale `log1p/expm1` for AQI**, **circular `sin/cos` for wind direction**).
  - `4–24 hours`: Strictly causal **same hour yesterday (`shift(24)`)**.
  - `> 24 hours`: Left unfilled and excluded from training; **imputed targets are never used for training or evaluation**.
- **Mask-and-Impute Peak Validation (`validate_imputation_quality`):**
  - `1–3h` AQI Log-Scale: **RMSE `7.843`**, **MAE `5.512`**, **R² `0.967`** (`Temperature RMSE = 0.641°C`).
  - High-AQI Alert Episodes (`true >= 140`, `n = 24`): **Peak RMSE `11.188`**, **Mean Bias `-10.263`**, **Near-Alert Recall (`>= 125`) `100.0%`**, **Strict `>= 140` Recall `54.2%`** — demonstrating why multi-source Open-Meteo fallback is prioritized and imputed targets are excluded.

---

## 🤖 Multi-Agent System, Exact SHAP & MLOps Automation
- **Hybrid Parallel + Conditional LangGraph Routing (`graph.py`, `state.py`):**
  - **`forecast_agent.py`:** Cold-start hydrates `bootstrap/` cache (`<1s`) & background-syncs Hopsworks Model Registry, verifies 100% training-serving feature schema parity (`schema_verified`), computes NY-local solar curves, and attaches `±1×RMSE` uncertainty bands.
  - **`alert_agent.py`:** Evaluates deterministic 6-metric hazard rules, attaches top local SHAP feature drivers (`drivers`), and uses `ChatPromptTemplate` + `AlertSummarySchema` (Pydantic structured output) for safety summaries (`alert_summary`).
  - **`weather_report_agent.py` & `drift_agent.py` (Parallel Fan-Out via `Annotated` Reducer):** Weather Report uses `ChatPromptTemplate` + `WeatherReportSchema` (Pydantic structured output) + a deterministic Compliance Critic score (`0–100`, preventing unit hallucinations), running concurrently with Drift Surveillance (`KS Data Drift` + `48h-bounded Rolling Residual Drift` + `TEAM_WEBHOOK_URL`), joined via `operator.add` reducer on `agent_logs` with LangSmith metadata tags.
  - **`copilot_agent.py`:** On-demand interactive Weather & MLOps Copilot powered by `@tool` bindings (`get_live_forecast_tool`, `get_shap_explainability_tool`, `get_model_tournament_tool`, `query_telemetry_and_drift_tool`, `get_seasonal_summary_tool`), explicit `tool_calls` → `ToolMessage` loop, bounded conversation memory, and offline deterministic tool fallback.
- **Full Family-Native SHAP Suite (`explainability.py`):** Uses `0.5*LinearExplainer + 0.5*TreeExplainer` (for `RidgeBoostingEnsemble`), `TreeExplainer` (`RF`/`HistGB`), `LinearExplainer` (`Ridge`), `GradientExplainer` (sequence LSTM), and exact SARIMAX PCA weights to render **Global Mean `|SHAP|` Bars**, **Exact Additive Waterfall (`E[f(x)] -> f(x)`)**, **Beeswarm Dispersion**, and **Top-Driver Dependence Plots**.
- **Full 2-Year EDA (`eda.py`):** Five-number summary (`Min, Q1, Median, Q3, Max`), `IQR`, `Skewness`, zero-inflated `3σ` tail %, Pearson/Spearman correlation toggle, 2-year distributions & monthly boxplots, NY-local 2×3 diurnal/seasonal curves, ACF (`1h..48h`) chart, and **One-Way ANOVA `F` + Kruskal-Wallis `H` (`p < 0.05`)** hypothesis tests.
- **CI/CD & Always-Awake Automation (`.github/workflows/`):**
  - `feature_pipeline.yml`: Hourly (`0 * * * *`) ingestion + hybrid LangGraph cycle with `actions/cache@v4`.
  - `training_pipeline.yml`: Daily (`0 19 * * *` / `00:00 PKT`) + drift-triggered 4-family training with 0.5% Hopsworks quota protection.
  - `keep_awake.yml`: Automated Playwright headless Chromium keep-alive (`0 */4 * * *`) preventing Streamlit Community Cloud free-tier sleep.
  - `ci_tests.yml`: Automated syntax & 8-suite pipeline verification on every push/PR to `main`.

---

## 📁 Repository Structure
| File | Responsibility |
| :--- | :--- |
| `feature_pipeline.py` | Ingestion, UTC alignment, range/missing-hour checks, tiered imputation & peak validation |
| `training_pipeline.py` | Atomic per-metric 4-family training, 3-fold `TimeSeriesSplit`, `Adjusted R²`, `Fit Ratio`, DM `p`-values & `+1h..+18h` anchors |
| `models_zoo.py` | Multi-season PCA `SarimaxForecaster`, 24h sequence `PyTorchLSTMRegressor` & `RidgeBoostingEnsemble` (`50% Ridge + 50% HistGB`) |
| `graph.py` / `state.py` | Conditional LangGraph `StateGraph` orchestration & shared `AgentWeatherState` |
| `forecast_agent.py` | Champion sync, auto-freshness, multi-horizon ML PCHIP trajectory & empirical RMSE cones |
| `alert_agent.py` | Deterministic 6-metric hazard rules + SHAP drivers + Groq safety summary |
| `weather_report_agent.py` | Schema-first `WeatherReportSchema`, Compliance Critic guard & deterministic fallback |
| `copilot_agent.py` | Grounded `@tool` calling Q&A copilot over forecasts, SHAP, benchmarks & drift |
| `drift_agent.py` | 5-metric KS (`stat`, `p`-val, mean/median) + rolling 24h residual drift + webhook & cooldown |
| `eda.py` / `explainability.py` | 2-year EDA (IQR/skewness, Spearman, ANOVA/Kruskal, ACF) & family-native Global/Local SHAP |
| `app.py` | 4-tab Streamlit production dashboard, hot-reload module guard & Verification Lab |
| `utils.py` | Thread-safe JSONL logs, 180d Open-Meteo, daemon Hopsworks sync & sanitization |
| `test_pipeline.py` | 8-suite end-to-end verification suite |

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
python test_pipeline.py        # Runs all 8 verification suites
streamlit run app.py
```

---

## 👨‍💻 Author
**Syed Muhammad Arham** (`syedmuhammadarham`) — 10Pearls SHINE Internship Cohort 10
