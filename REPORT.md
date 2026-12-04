# AgentWeather — Final Technical Report
**10Pearls SHINE Internship Program — Cohort 10 (Data Science Track)**  
**Author:** Syed Muhammad Arham (`syedmuhammadarham`)  
**Target City:** New York, USA (`40.7128° N, -74.0060° W`)  
**Repository:** [https://github.com/SMArham/AgentWeather](https://github.com/SMArham/AgentWeather)  
**Live Dashboard:** [https://agentweather1001.streamlit.app/](https://agentweather1001.streamlit.app/)

---

## 1. Data Sources, Alignment & Collection Strategy
- **Historical Backfill (2 Years / 17,533 Hourly Rows):** Sourced from the keyless **Open-Meteo Historical Weather & Air Quality Archive** fetched reliably in **180-day chunks**, seamlessly bridged up to the current UTC hour via the Open-Meteo recent forecast/observation API (`past_days=3`).
- **Live Hourly Ingestion & Source-Priority Fusion:** Combines **OpenWeather Live**, **AQICN Live**, and **Open-Meteo Live** into one aligned hourly schema (`AQICN_Live ➔ Open-Meteo_Live ➔ Fallback` for AQI; `OpenWeather_Live + Open-Meteo_Live UV ➔ Open-Meteo_Live ➔ Fallback` for weather), preventing synthetic simulated AQI overrides whenever `Open-Meteo_Live` is reachable.
- **Hourly UTC Alignment & Pre-Storage Validation (`feature_pipeline.py`):**
  1. Converts all timestamps to **UTC** and floors to exact 1-hour boundaries (`floor("h")`).
  2. Averages multiple readings within the same UTC hour (`mean()`, preferring observed non-imputed readings).
  3. Validates physical value ranges (`temperature: [-60, 60]°C`, `humidity: [0, 100]%`, `aqi: [0, 500]`, `uv_index: [0, 16]`, `wind_speed: [0, 100] m/s`, `wind_deg: [0, 360]°`, `precipitation: [0, 500] mm`), nullifying out-of-range anomalies before imputation.
  4. Reindexes onto a continuous 1-hour UTC grid to explicitly detect missing hours and guarantee zero duplicates before syncing to **Hopsworks Feature Store (`Agent_Weather1` ➔ `agent_weather_features:v5`)**.

---

## 2. Tiered Imputation, Target Exclusion & Validation
- **Tiered Gap-Filling Strategy (`apply_tiered_imputation`):**
  1. **Short Gaps (`1–3 hours`):** Linear interpolation (`limit_area="inside"`), using **log-scale interpolation (`log1p` / `expm1`) for AQI** to better handle skewed pollutant dynamics and **circular `sin`/`cos` interpolation for wind direction**.
  2. **Medium Gaps (`4–24 hours`):** Strictly causal **same hour yesterday (`shift(24)`)**.
  3. **Long Gaps (`> 24 hours`):** Never fabricated; left as `NaN` and excluded prior to training.
- **Persistent `is_imputed` Tracking & Zero Target Leakage:** Tracks per-metric `{metric}_is_imputed` and row-level `is_imputed` (`0`/`1`) flags across hourly runs. During training (`training_pipeline.py`), `T+24h` targets are aligned by **exact UTC timestamp (`timestamp + 24h`)** and **any imputed target row (`target_is_imputed == 1`) is strictly excluded** ("never train on imputed target values").
- **Engineered Features (30 Features):** Cyclical temporal & seasonal encodings (`sin_hour`, `cos_hour`, `sin_month`, `cos_month`), orthogonal wind vectors (`wind_u`, `wind_v`), past-only lags (`1h`, `3h`, `24h`), rolling means (`3h`, `6h`, `24h`), and hourly rate-of-change (`diff()`).

### Imputation Validation Benchmark (Masking Known Values + High-AQI Peak Check)
Known clean observations (including `aqi >= 140` alert episodes, max `203.0`) were masked across `1–3h` and `4–24h` outage windows and imputed (`validate_imputation_quality`):

| Validation Scenario | Hours Tested | RMSE | MAE | Key Finding |
| :--- | :---: | :---: | :---: | :--- |
| **1–3h Short Gaps — AQI (Log-Scale)** | 60 | **7.843** | **5.512** | `R² = 0.967` (Linear baseline RMSE: `7.538`) |
| **1–3h Short Gaps — Temperature (°C)** | 60 | **0.641** | **0.533** | Sub-1°C error across short outages |
| **4–24h Medium Gaps — AQI (Same-Hour-Yesterday)** | 36 | **36.372** | **27.556** | Higher variance during multi-hour air-mass shifts |
| **High-AQI Alert Peaks (`true >= 140`)** | 24 | **11.188** | **10.263** | Mean Bias: **`-10.263`** · Strict `>=140` Recall: **`54.2%`** · Near-Alert (`>=125`): **`100.0%`** |

> **Peak Validation Insight:** Masking multi-hour windows directly over sharp AQI spikes reveals `-10.263` AQI peak attenuation (`54.2%` strict `>= 140` recall vs `100.0%` within `>= 125`). This empirically validates two critical design safeguards: (1) **never training forecasting models on imputed target rows**, and (2) prioritizing **live multi-source Open-Meteo fallback** ahead of gap interpolation.

---

## 3. Model Choices ("One Model Per Metric"), Split & Benchmarks
Following the recommended **one model per metric** architecture, each of the 6 target metrics independently trains and evaluates 4 candidate models across 3 model families using a strict **70% Train / 15% Validation / 15% Out-of-Sample Test** chronological split (`T+24h` exact timestamp targets, `0` imputed targets included):
1. **Statistical Time-Series:** `SARIMAX` (`statsmodels`)
2. **Classical ML:** `RidgeCV` & `RandomForestRegressor` (`scikit-learn`)
3. **Deep Learning:** `PyTorch LSTM` (`torch.nn.LSTM`)

### Benchmarks (Beats 24h Naive Persistence Baseline Across All 6 Metrics)
| Metric | Champion Model | Val Naive RMSE | Val Champion RMSE | Val MAE | Val R² | Test RMSE (Champ / Naive) | Test R² | Improvement |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Precipitation** | Classical RidgeCV | 1.136 | **0.810** | 0.266 | -0.012 | **0.779** / 1.094 | 0.001 | **+28.7%** |
| **Wind Speed** | Deep Learning LSTM | 1.516 | **1.170** | 0.914 | 0.166 | **1.332** / 1.588 | 0.088 | **+22.8%** |
| **Humidity** | Deep Learning LSTM | 19.856 | **16.048** | 12.876 | 0.401 | **12.610** / 15.103 | 0.440 | **+19.2%** |
| **AQI** | Deep Learning LSTM | 21.751 | **17.618** | 12.818 | 0.441 | **12.676** / 17.359 | 0.408 | **+19.0%** |
| **UV Index** | Classical Random Forest | 1.159 | **1.015** | 0.495 | 0.818 | **0.608** / 0.685 | 0.826 | **+12.4%** |
| **Temperature** | Classical RidgeCV | 3.619 | **3.275** | 2.524 | 0.699 | **2.960** / 3.197 | 0.795 | **+9.5%** |

*Hardest Metric Note:* Precipitation (`0.0 mm` for ~90% of hours with abrupt convective spikes) exhibits near-zero variance explained (`R² ≈ 0`) 24 hours ahead, yet Ridge regularization cuts RMSE by **+28.7%** over 24h persistence (`0.810` vs `1.136`, and `0.779` vs `1.094` out-of-sample). Temperature and UV Index follow persistent diurnal solar cycles (`R² = 0.795` and `0.826` out-of-sample).

---

## 4. Issues Encountered & Engineering Fixes
1. **Hopsworks Arrow Flight Timeouts, Lock Reentrancy & Batch Materialization:** Resolved 15-minute Arrow Flight hangs by wrapping `fg.read()` in `safe_fg_read()` with hard timeouts, converted `_HOPSWORKS_LOCK` to `threading.RLock()` + separate `_HOPSWORKS_LOG_LOCK` to prevent nested lock deadlock, chunked initial `v5` Feature Store backfill into `4,000–4,600` row HUDI inserts with `wait_for_job=True`, and added Model Registry cold-start sync (`agentweather_training_report`) so Streamlit Cloud and hourly CI runners load registered champions without retraining every hour.
2. **Open-Meteo Archive Timeouts & Sub-Hourly Duplicate Alignment:** Large single-call 730-day archive queries occasionally hit read timeouts; splitting into **180-day chunks** with retry + 3-day recent forecast bridging eliminated timeouts and sub-hourly duplicate drift that previously shifted positional `shift(-24)` targets.
3. **Stateless CI/CD Logging & Model Drift Alignment:** Replaced fire-and-forget daemon log threads with `flush_hopsworks_logs()` at CLI exit (`graph.py`), merged local JSONL and Hopsworks `agent_observability_logs` in `app.py` and `drift_agent.py` (enabling persistent 12h retrain cooldowns across stateless GitHub Actions runs), and fixed `compute_model_drift` to match forecasts from **18–30h prior** against current observed values rather than freshly written `T+24h` forecasts.
4. **Seasonal Drift, Groq Model Availability & PKT Sync:** Compared live 7-day windows against a rolling 30-day seasonal reference (`KS < 0.65`), updated Groq from deprecated `llama-3.1-8b-instant` (caught via `failure_log.jsonl` `404`) to `openai/gpt-oss-120b` with `max_retries=2` + deterministic fallback, and standardized UI/ledgers on `Asia/Karachi` (`PKT`) with UTC backend alignment.

---

## 5. Agentic Performance, Dashboard & Verification
- **LangGraph Graph (`graph.py`):** Four agents (`Forecast ➔ Alert ➔ Weather Report ➔ Drift`) share `AgentWeatherState` persisted via Forecast Ledger.
- **Dashboard Deliverables (`app.py`):** Displays both **24h single-value KPI cards** and **24-hour hourly trajectory curves** (plus CSV export), news-style LLM briefing, 6-metric hazard alerts (`General Public`, `Sensitive Groups`, `Outdoor Workers`), 3-family model tournament benchmarks, EDA + Global/Local SHAP attributions, Data Alignment & Imputation Peak Validation KPIs, and merged Local + Cloud observability logs with live failure/drift simulation controls.
- **End-to-End Verification (`test_pipeline.py`):** **7/7 verification suites passing** covering live ingestion (`OpenWeather_Live`, `AQICN_Live`), hourly alignment/CRUD/range checks, 3-family tournament superiority over Naive baselines, LangGraph + Groq/fallback + PKT timezone, 6-metric alerts + SHAP, audit ledgers, and tiered imputation + high-AQI peak validation.
