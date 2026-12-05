# AgentWeather — Final Technical Report
**10Pearls SHINE Internship Program — Cohort 10 (Data Science Track)**  
**Author:** Syed Muhammad Arham (`syedmuhammadarham`)  
**Target City:** New York, USA (`40.7128° N, -74.0060° W`)  
**Repository:** [https://github.com/SMArham/AgentWeather](https://github.com/SMArham/AgentWeather)  
**Live Dashboard:** [https://agentweather1001.streamlit.app/](https://agentweather1001.streamlit.app/)

---

## 1. Data Sources, Alignment & Collection Strategy
- **Historical Backfill (2 Years / 17,550+ Hourly Rows):** Sourced from the keyless **Open-Meteo Historical Weather & Air Quality Archive** fetched reliably in **180-day chunks**, bridged up to the current UTC hour via the Open-Meteo recent forecast/observation API (`past_days=3`).
- **Live Hourly Ingestion & Source-Priority Fusion:** Combines **OpenWeather Live**, **AQICN Live**, and **Open-Meteo Live** into one aligned hourly schema (`AQICN_Live ➔ Open-Meteo_Live ➔ Fallback` for AQI; `OpenWeather_Live + Open-Meteo_Live UV ➔ Open-Meteo_Live ➔ Fallback` for weather), preventing synthetic simulated AQI overrides whenever `Open-Meteo_Live` is reachable.
- **Hourly UTC Alignment & Pre-Storage Validation (`feature_pipeline.py`):**
  1. Converts all timestamps to **UTC** and floors to exact 1-hour boundaries (`floor("h")`).
  2. Averages multiple readings within the same UTC hour (`mean()`, preferring observed non-imputed readings).
  3. Validates physical value ranges (`temperature: [-60, 60]°C`, `humidity: [0, 100]%`, `aqi: [0, 500]`, `uv_index: [0, 16]`, `wind_speed: [0, 100] m/s`, `wind_deg: [0, 360]°`, `precipitation: [0, 500] mm`), nullifying out-of-range anomalies before imputation.
  4. Reindexes onto a continuous 1-hour UTC grid to explicitly detect missing hours and guarantee zero duplicates before syncing to **Hopsworks Feature Store (`Agent_Weather1` ➔ `agent_weather_features:v5`)**.

---

## 2. Tiered Imputation, Target Exclusion & Validation
- **Tiered Gap-Filling Strategy (`apply_tiered_imputation`):**
  1. **Short Gaps (`1–3 hours`):** Linear interpolation (`limit_area="inside"`), using **log-scale interpolation (`log1p` / `expm1`) for AQI** and **circular `sin`/`cos` interpolation for wind direction**.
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
Following the recommended **one model per metric** architecture, each of the 6 target metrics independently evaluates 4 candidate models across 3 model families on a strict **70% Train / 15% Validation / 15% Out-of-Sample Test** chronological split (`T+24h` exact timestamp targets across `17,550+` clean hourly rows, `0` imputed targets included), alongside 24 causal intermediate `RidgeCV` anchor models (`+1h/+3h/+6h/+12h`) for PCHIP multi-horizon trajectory inference:
1. **Statistical Time-Series:** Contiguous 1-hour `SARIMAX(1,0,1)` (`statsmodels`) paired with global multi-season PCA exogenous space (saving `ar_coef_`)
2. **Classical ML:** `RidgeCV` & `RandomForestRegressor` (`scikit-learn`)
3. **Deep Learning:** True 24-hour sliding-sequence `PyTorch LSTM` (`torch.nn.LSTM`, `(batch, 24, F)` with mini-batch AdamW, dropout regularization, and internal 12% chronological early stopping; existing `6h` UV incumbent preserved by the 0.5% promotion gate)

### Benchmarks (Beats 24h Naive Persistence Baseline Across All 6 Metrics)
| Metric | Champion Model | Val Naive RMSE | Val Champion RMSE | Val MAE | Val R² | Test RMSE (Champ / Naive) | Test R² | Improvement |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Precipitation** | Statistical SARIMAX (1h) | 1.140 | **0.807** | 0.293 | 0.007 | **0.778** / 1.091 | -0.009 | **+29.2%** |
| **Wind Speed** | Deep Learning LSTM (24h Seq) | 1.520 | **1.162** | 0.908 | 0.177 | **1.335** / 1.585 | 0.085 | **+23.6%** |
| **Humidity** | Classical RidgeCV | 19.852 | **16.134** | 13.125 | 0.395 | **12.791** / 15.101 | 0.423 | **+18.7%** |
| **UV Index** | Deep Learning LSTM (6h Seq) | 1.157 | **0.970** | 0.508 | 0.833 | **0.616** / 0.686 | 0.821 | **+16.2%** |
| **AQI** | Classical RidgeCV | 21.747 | **18.569** | 13.139 | 0.378 | **12.275** / 17.385 | 0.449 | **+14.6%** |
| **Temperature** | Classical RidgeCV | 3.618 | **3.275** | 2.524 | 0.698 | **2.972** / 3.204 | 0.793 | **+9.5%** |

*All 3 Model Families Represented:* Contiguous-1h `Statistical_SARIMAX` cut Precipitation error by **+29.2%** over 24h persistence (`0.807` vs `1.140`), `DeepLearning_LSTM` won both Wind Speed (`24h` sequence, **+23.6%**) and UV Index (**+16.2%**), and `Classical_Ridge` led Humidity, AQI, and Temperature (strong diurnal solar cycles, `R² = 0.793` out-of-sample).

---

## 4. Issues Encountered & Engineering Fixes
1. **Atomic Model-Report Sync, Sequence Overfitting & Hopsworks Quota Guard:** Detected stale `.joblib` champion artifacts falling out of sync with `training_report.joblib` when newer candidates didn't beat the local incumbent; enforced atomic incumbent validation + persistence in `training_pipeline.py` alongside `MIN_IMPROVEMENT_FACTOR = 0.995` (0.5% minimum improvement gate) to protect Hopsworks' 100-model free-tier quota, upgraded `SarimaxForecaster` to contiguous 1-hour ARMA fitting + multi-season PCA, and upgraded `PyTorchLSTMRegressor` to a 24-hour sequence window `(batch, 24, F)` with chronological early stopping + dropout.
2. **Multi-Horizon ML Trajectory, Solar Phase & Family-Native SHAP:** Fixed `forecast_agent.py` computing New York's solar UV/diurnal cycles in `PKT` (`UTC+5`) instead of `America/New_York` (`UTC-5`), upgraded the 24h hourly curve from static sine waves to causal PCHIP interpolation across `+1h/+3h/+6h/+12h/+24h` ML predictions (`±1×RMSE` bands), and upgraded `explainability.py` to exact family-native SHAP (`LinearExplainer` for Ridge, `GradientExplainer` over sequence tensors for PyTorch LSTM, `TreeExplainer` for Random Forest, and exact linear PCA weights for SARIMAX).
3. **Hopsworks Arrow Flight Timeouts, Lock Reentrancy & Batch Materialization:** Resolved 15-minute Arrow Flight hangs via `safe_fg_read()`, eliminated nested lock deadlock with `threading.RLock()` + `_HOPSWORKS_LOG_LOCK`, materialized `agent_weather_features:v5` in clean `4,000–4,600` row HUDI batches, and chunked Open-Meteo 730-day archive queries into 180-day batches + 3-day live bridges.
4. **Hybrid Parallel + Conditional LangGraph, Waterfall/Beeswarm SHAP, Keep-Awake & Fast Cloud Cold Start:** Upgraded `graph.py` / `state.py` with `Annotated[List, operator.add]` reducers so `DriftAgent` executes concurrently alongside conditional `WeatherReportAgent` with LangSmith run metadata tags; added training-serving schema parity verification in `forecast_agent.py`; expanded `explainability.py` & `app.py` to full additive **SHAP Waterfall (`E[f(x)] -> f(x)`)**, **Beeswarm**, and **Dependence** plots (keeping SHAP strictly superior to LIME's perturbation sensitivity per project XAI analysis); set `reasoning_effort="low"` + `max_tokens=1500` on Groq `openai/gpt-oss-120b` to stop mid-sentence cutoffs; bounded rolling residual drift to a 48h window; and added compressed `bootstrap/` warm-start caching, `@st.cache_data` shared state (`~0.5s` cached UI renders), and `.github/workflows/keep_awake.yml` (`0 */4 * * *`) to prevent Streamlit Cloud hibernation.

---

## 5. Agentic Performance, EDA & Verification
- **LangGraph Graph (`graph.py`, `state.py`):** Hybrid sequential + conditional + parallel fan-out architecture (`Forecast ➔ Alert ➔ [Conditional Weather Report || Drift]`) with `Annotated` `operator.add` log reducers and LangSmith tracing metadata.
- **SHAP-Grounded Briefings, Schema-First Outputs & Tool-Calling Copilot (`alert_agent.py`, `weather_report_agent.py`, `copilot_agent.py`):** Hazard alerts attach top local SHAP drivers and `AlertSummarySchema` summaries; weather broadcasts pair reusable `ChatPromptTemplate` + Pydantic `WeatherReportSchema` with exact deterministic metric rendering and a deterministic Compliance Critic guard (`report_quality_score`, eliminating unit hallucinations); and an interactive on-demand Copilot (`copilot_agent.py`) answers user questions using `@tool` calls (`tool_calls` → `ToolMessage` loop) and bounded conversation memory over live forecasts, SHAP attributions, tournament benchmarks, and telemetry history without slowing startup or adding vector-DB bloat.
- **Thorough 2-Year EDA & Full SHAP Dashboard (`eda.py`, `explainability.py`, `app.py`):** Displays 24h KPIs + Multi-Horizon ML PCHIP trajectory curves (`+1h/+3h/+6h/+12h/+24h`) with `±1×RMSE` bands, 2-year distributions + monthly seasonal boxplots, NY-local 6-metric diurnal & 12-month seasonal trends, temporal ACF (`1h..48h`) bar chart & lag table, Global SHAP Bar + Waterfall (`E[f(x)] -> f(x)`) + Beeswarm + Dependence plots, Training-Serving Parity status, Imputation Peak Validation KPIs, on-demand Copilot chat, and merged Local + Hopsworks observability logs.
- **CI/CD & End-to-End Verification (`test_pipeline.py`, `.github/workflows/`):** Automated hourly ingestion (`feature_pipeline.yml` with `TEAM_WEBHOOK_URL`), daily training (`training_pipeline.yml`), 4-hour Playwright keep-awake (`keep_awake.yml`), and push/PR CI verification (`ci_tests.yml`) with **8/8 verification suites passing** (including SHAP additivity checks, parallel LangGraph assertions, Pydantic compliance checks, and tool-calling Copilot tests) and zero `AppTest` exceptions.
