# AgentWeather — Final Technical Report
**10Pearls SHINE Internship Program — Cohort 10 (Data Science Track)**  
**Author:** Syed Muhammad Arham (`syedmuhammadarham`)  
**Target City:** New York, USA (`40.7128° N, -74.0060° W`)  
**Repository:** [https://github.com/SMArham/AgentWeather](https://github.com/SMArham/AgentWeather)  
**Live Dashboard:** [https://agentweather1001.streamlit.app/](https://agentweather1001.streamlit.app/)

---

## 1. Data Sources & Collection Strategy
- **Historical Backfill (2 Years / 17,526+ Hourly Rows):** Sourced from the keyless **Open-Meteo Historical Weather & Air Quality Archive** (`2024-12-01` to `2026-12-01`) covering all four New York seasons.
- **Live Hourly Ingestion:** Fuses **OpenWeather API**, **AQICN API**, and **Open-Meteo Live API** into one aligned hourly schema.
- **Training-Serving Skew Mitigation:** Maintains consistent units and schema across backfill and live serving, synced to **Hopsworks Feature Store (`Agent_Weather1` -> `agent_weather_features:v3`)**.

---

## 2. Imputation & Feature Engineering
- **Imputation Strategy (Strictly Causal — Zero Future Leakage):** Missing sensor values are cast safely to numeric (`errors="coerce"`) and imputed via **causal forward-fill (`ffill()`)** (plus boundary index-0 handling only if leading row 0 is missing) *before* derived features are computed (`0 NaNs` across 17,526+ rows, preventing any future value from leaking into past timestamps).
- **Engineered Features (30+ Features):**
  - Cyclical temporal & annual seasonal encodings (`sin_hour`, `cos_hour`, `sin_month`, `cos_month`).
  - Orthogonal **Wind Vector Decomposition** (`wind_u`, `wind_v`).
  - Past-only **Lags (`1h`, `3h`, `24h`)**, **Rolling Windows (`3h`, `6h`, `24h`)**, and hourly rate-of-change (`diff()`).

---

## 3. Model Choices, Split & Benchmarks
Targets are shifted **24 hours ahead ($T+24$)**, reserving the newest 24h strictly for forecasting. Data is split chronologically (**70% Train / 15% Validation / 15% Out-of-Sample Test**). Every metric evaluates three model families independently (**Method 1**):
1. **Statistical:** `SARIMAX` (`statsmodels`)
2. **Classical ML:** `RidgeCV` & `RandomForestRegressor` (`scikit-learn`)
3. **Deep Learning:** `PyTorch LSTM` (`torch.nn.LSTM`)

### Validation Results (Beats 24h Naive Baseline Across All 6 Metrics)
| Metric | Champion Model | Naive Baseline (RMSE) | Champion (RMSE) | Improvement |
| :--- | :--- | :---: | :---: | :---: |
| **Precipitation** | Classical RidgeCV | 1.126 | **0.811** | **+28.0%** |
| **Wind Speed** | Deep Learning LSTM | 1.511 | **1.183** | **+21.7%** |
| **Humidity** | Deep Learning LSTM | 19.914 | **16.173** | **+18.8%** |
| **AQI** | Deep Learning LSTM | 21.726 | **17.650** | **+18.8%** |
| **UV Index** | Classical Random Forest | 1.168 | **1.016** | **+13.0%** |
| **Temperature** | Classical RidgeCV | 3.651 | **3.291** | **+9.9%** |

*Hardest Metric Note:* Precipitation is the most volatile 24h-ahead metric because it remains `0.0 mm` for ~90% of hours and spikes abruptly during storms, whereas temperature and UV follow persistent diurnal cycles.

---

## 4. Issues Encountered & Engineering Fixes
1. **Hopsworks Serverless Format & Schema Compatibility:** Resolved default `DELTA` Spark dependency errors by configuring `time_travel_format="HUDI"`, `online_enabled=True`, explicit `int64` casting, `keep_original_files=True` on Model Registry exports, and thread-safe `_HOPSWORKS_LOCK` for async logging.
2. **Seasonal vs Genuine Data Drift:** Comparing December live hours against a 2-year summer-inclusive pool caused false KS drift alerts. Fixed by comparing live 24h against a **rolling 30-day seasonal reference window** with a 12-hour retraining cooldown.
3. **Groq Model Availability & Fallback Audit:** Detected `404 model_not_found` for legacy Llama IDs via `failure_log.jsonl`, updated to `openai/gpt-oss-120b` with `max_retries=2` and deterministic template fallback.
4. **Timezone Alignment (`Asia/Karachi`, PKT):** Enforced `ZoneInfo("Asia/Karachi")` across deployed Streamlit UI, weather briefings, and audit ledgers while keeping backend Feature Store joins in UTC.

---

## 5. Agentic Performance & Observability
- **LangGraph Graph (`graph.py`):** Four agents (`Forecast ➔ Alert ➔ Weather Report ➔ Drift`) share `AgentWeatherState` and persist state via `forecast_ledger.jsonl`.
- **Alerts:** Deterministic rules cover all 6 metrics across **General Public**, **Sensitive Groups**, and **Outdoor Workers**.
- **Audit Trails:** Every prediction, LLM prompt/response/latency/failure, and KS-test drift score is logged locally and synced to Hopsworks (`agent_observability_logs`).
