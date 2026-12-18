# AgentWeather — Final Technical Report
**10Pearls SHINE Internship Program — Cohort 10 (Data Science Track)**  
**Author:** Syed Muhammad Arham (`syedmuhammadarham`)  
**Target City:** New York, USA (`40.7128° N, -74.0060° W`)  
**Repository:** [https://github.com/SMArham/AgentWeather](https://github.com/SMArham/AgentWeather)  
**Live Dashboard:** [https://agentweather1001.streamlit.app/](https://agentweather1001.streamlit.app/)

---

## 1. Data Sources, Alignment & Collection Strategy
- **Historical Backfill (2 Years / 17,853+ Hourly Rows, Fixed Source Mapping):**
  - **Temperature (`temperature_2m`), Humidity (`relative_humidity_2m`), Precipitation Amount (`precipitation` mm), Wind Speed (`wind_speed_10m`), Wind Direction (`wind_direction_10m`):** Sourced from **Open-Meteo Historical Weather (`archive-api.open-meteo.com/v1/archive`, ERA5)** in 180-day chunks (`0` missing rows).
  - **Air Quality (`us_aqi`) & Solar UV Index (`uv_index`):** Sourced from **Open-Meteo Historical Air Quality (`air-quality-api.open-meteo.com/v1/air-quality`)**, bridged cleanly over recent lag hours via `api.open-meteo.com/v1/forecast` (`past_days=3`). Rain probability (%) is derived deterministically from predicted `precipitation` and `humidity` (`forecast_agent.py`).
- **Fixed Primary + Backup Order, Sensor Staleness Guard & Failure Audit (`utils.py`, `feature_pipeline.py`):** Sources never swap silently when healthy. Each hourly run uses a strict fixed priority chain (`OpenWeather_Live ➔ Open-Meteo_Live ➔ Simulated` for Weather; `AQICN_Live ➔ Open-Meteo_Live ➔ Simulated` for AQI; `Open-Meteo_Live` for UV Index), never appends simulated readings into training history, validates live sensor timestamps against a strict **3.0-hour staleness threshold** (using timezone-aware WAQI `time.iso` and OpenWeather UTC `dt`, rejecting unavailable `"-"` or stale readings to the backup feed), records per-hour provenance (`source_provenance` ledger with `backup_used`, `aqicn_age_minutes`, & anomaly flags), and logs all primary outages, stale-sensor fallbacks, Hopsworks/Webhook/LLM errors into **`drift_log` + `failure_log`** (`Failed API & Agent Calls`).
- **Hourly UTC Alignment & Pre-Storage Validation (`feature_pipeline.py`):**
  1. Converts all timestamps to **UTC** and floors to exact 1-hour boundaries (`floor("h")`).
  2. Averages multiple readings within the same UTC hour (`mean()`, preferring observed non-imputed readings).
  3. Validates physical value ranges (`temperature: [-60, 60]°C`, `humidity: [0, 100]%`, `aqi: [0, 500]`, `uv_index: [0, 16]`, `wind_speed: [0, 100] m/s`, `wind_deg: [0, 360]°`, `precipitation: [0, 500] mm`) plus domain-physics anomalies (dead-sensor `aqi <= 0.0` and New York local nighttime `22:00..04:00` `uv_index > 1.0`), nullifying invalid readings before imputation.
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
Following the **one model per metric** architecture, each of the 6 target metrics independently evaluates **6 candidate models across 4 model families** on a strict **70% Train / 15% Validation / 15% Out-of-Sample Test** chronological split (`T+24h` exact timestamp targets across `17,591+` clean hourly rows, `0` imputed targets included), paired with **3-fold chronological `TimeSeriesSplit` CV**, **`Adjusted R²`**, **Overfit Ratio (`Val/Train RMSE`)**, **Diebold-Mariano HAC MSE significance test (`h=24` lag)** vs 24h Naive Persistence, **68%/95% Prediction Interval (PI) calibration**, and 30 leak-free `70/15/15` intermediate `RidgeCV` anchors (`+1h/+3h/+6h/+12h/+18h`):
1. **Statistical Time-Series:** Contiguous 1-hour `SARIMAX(1,0,1)` (`statsmodels`) paired with global multi-season PCA exogenous space (saving `ar_coef_`)
2. **Classical ML:** `RidgeCV`, `RandomForestRegressor`, and `HistGradientBoostingRegressor` (`scikit-learn`)
3. **Deep Learning:** True 24-hour sliding-sequence `PyTorch LSTM` (`torch.nn.LSTM`, `(batch, 24, F)` with mini-batch AdamW, dropout regularization, and internal 12% chronological early stopping; existing `6h` UV incumbent preserved by the 0.5% promotion gate)
4. **Hybrid Linear + Tree Ensemble:** `RidgeBoostingEnsemble` (`50% RidgeCV + 50% HistGradientBoostingRegressor`), combining extrapolated Ridge seasonality/trends with non-linear gradient-boosted residual interactions while preserving exact additive SHAP (`0.5 * LinearExplainer + 0.5 * TreeExplainer`).

### Benchmarks (Beats 24h Naive Persistence Significantly Across All 6 Metrics, $p_{\text{DM}} < 0.05$)
| Metric | Champion Model | Val Naive RMSE | Val Champ RMSE | Val R² | Test RMSE (Champ / Naive) | Test Adj R² | Fit Ratio (Val/Tr) | Improvement | DM `p`-val / PI (68%/95%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Precipitation** | Statistical SARIMAX (1h) | 1.135 | **0.802** | 0.009 | **0.780** / 1.089 | -0.024 | `1.30x` | **+29.4%** | `0.0019` / `95.4% / 97.2%` |
| **Wind Speed** | Deep Learning LSTM (24h Seq) | 1.534 | **1.162** | 0.177 | **1.331** / 1.580 | 0.082 | `0.88x` | **+23.6%** | `0.0023` / `66.7% / 93.1%` |
| **Humidity** | Classical RidgeCV | 19.612 | **16.134** | 0.395 | **12.764** / 15.224 | 0.414 | `1.16x` | **+18.7%** | `0.0003` / `79.4% / 98.8%` |
| **AQI** | Ensemble (Ridge + HistGB) | 21.705 | **18.128** | 0.404 | **12.186** / 17.762 | 0.454 | `1.53x` | **+16.5%** | `< 1e-4` / `85.9% / 99.0%` |
| **UV Index** | Deep Learning LSTM (6h Seq) | 1.158 | **0.970** | 0.833 | **0.605** / 0.676 | 0.822 | `1.84x` | **+16.2%** | `0.0314` / `92.3% / 97.3%` |
| **Temperature** | Ensemble (Ridge + HistGB) | 3.610 | **3.183** | 0.700 | **2.867** / 3.258 | 0.801 | `1.12x` | **+11.8%** | `0.0079` / `75.0% / 96.7%` |

*All 4 Model Families & Complete Statistical Significance:* Contiguous-1h `Statistical_SARIMAX` cut Precipitation error by **+29.4%** (`p_DM = 0.0019`), `DeepLearning_LSTM` led Wind Speed (`+23.6%`) and UV Index (`+16.2%`, `Adj R² = 0.822`), `Classical_Ridge` led Humidity (`+18.7%`), and the newly added **`Ensemble_Ridge_HGB`** cut Temperature Test RMSE from `3.063` to **`2.867`** (`Test R² = 0.803`, `Adj R² = 0.801`, `Fit Ratio = 1.12x`, `p_DM = 0.0079`) and AQI Test RMSE from `12.826` to **`12.186`** (`p_DM < 1e-4`). **All 6 metrics now achieve strict $p_{\text{DM}} < 0.05$** under 24h-HAC variance adjustment.

---

## 4. Issues Encountered & Engineering Fixes
1. **Atomic Model-Report Sync, Sequence Overfitting & Hopsworks Quota Guard:** Detected stale `.joblib` champion artifacts falling out of sync with `training_report.joblib` when newer candidates didn't beat the local incumbent; enforced atomic incumbent validation + persistence in `training_pipeline.py` alongside `MIN_IMPROVEMENT_FACTOR = 0.995` (0.5% minimum improvement gate) to protect Hopsworks' 100-model free-tier quota, upgraded `SarimaxForecaster` to contiguous 1-hour ARMA fitting + multi-season PCA, and upgraded `PyTorchLSTMRegressor` to a 24-hour sequence window `(batch, 24, F)` with chronological early stopping + dropout.
2. **Multi-Horizon ML Trajectory, Solar Phase & Family-Native SHAP:** Fixed `forecast_agent.py` computing New York's solar UV/diurnal cycles in `PKT` (`UTC+5`) instead of `America/New_York` (`UTC-5`), upgraded the 24h hourly curve from static sine waves to causal PCHIP interpolation across `+1h/+3h/+6h/+12h/+18h/+24h` ML predictions (`±1×RMSE` bands), and upgraded `explainability.py` to exact family-native SHAP (`LinearExplainer` for Ridge, `GradientExplainer` over sequence tensors for PyTorch LSTM, `TreeExplainer` for Random Forest, and exact linear PCA weights for SARIMAX).
3. **Hopsworks Arrow Flight Timeouts, Lock Reentrancy & Batch Materialization:** Resolved 15-minute Arrow Flight hangs via daemon-thread `safe_fg_read()`, eliminated nested lock deadlock with `threading.RLock()` + `_HOPSWORKS_LOG_LOCK`, materialized `agent_weather_features:v5` in clean `4,000–4,600` row HUDI batches, and chunked Open-Meteo 730-day archive queries into 180-day batches + 3-day live bridges.
4. **Hybrid Parallel + Conditional LangGraph, Hot-Reload Safety, Keep-Awake & Fast Cloud Cold Start:** Upgraded `graph.py` / `state.py` with `Annotated[List, operator.add]` reducers and full cached report carry-forward (`latest_weather_report.md`); added dependency-ordered `sys.modules` hot-reload guard in `app.py` to eliminate post-deploy Streamlit Cloud `ImportError`; expanded `explainability.py` & `app.py` to full additive **SHAP Waterfall**, **Beeswarm**, and **Dependence** plots plus readable 2×3 native-scale diurnal/seasonal subplots; set `reasoning_effort="low"` on Groq; bounded rolling residual drift to a 48h window; and added compressed `bootstrap/` warm-start caching + `.github/workflows/keep_awake.yml`.

---

## 5. Agentic Performance, EDA & Verification
- **LangGraph Graph (`graph.py`, `state.py`):** Hybrid sequential + conditional + parallel fan-out architecture (`Forecast ➔ Alert ➔ [Conditional Weather Report || Drift]`) with `Annotated` `operator.add` log reducers and LangSmith tracing metadata.
- **SHAP-Grounded Briefings, Schema-First Outputs & Tool-Calling Copilot (`alert_agent.py`, `weather_report_agent.py`, `copilot_agent.py`):** Hazard alerts attach top local SHAP drivers and `AlertSummarySchema` summaries; weather broadcasts pair reusable `ChatPromptTemplate` + Pydantic `WeatherReportSchema` with exact deterministic metric rendering and a deterministic Compliance Critic guard (`report_quality_score`, eliminating unit hallucinations); and an interactive on-demand Copilot (`copilot_agent.py`) answers user questions using `@tool` calls (`tool_calls` → `ToolMessage` loop) and bounded conversation memory over live forecasts, SHAP attributions, tournament benchmarks, and telemetry history without slowing startup or adding vector-DB bloat.
- **Thorough 2-Year EDA & Full SHAP Dashboard (`eda.py`, `explainability.py`, `app.py`):** Displays 24h KPIs + Multi-Horizon ML PCHIP trajectory curves (`+1h..+24h`) with empirical horizon RMSE cones, Five-Number Summary (`Min, Q1, Median, Q3, Max`) + `IQR` + `Skewness` + zero-inflated `3σ` tail %, Pearson vs Spearman correlation toggle, monthly seasonal boxplots, NY-local 2×3 native-scale diurnal/seasonal subplots, ACF (`1h..48h`) chart, **One-Way ANOVA `F` + Kruskal-Wallis `H` (`p < 0.05`)** hypothesis tests, full additive SHAP suite (Global Bar + Waterfall + Beeswarm + Dependence across all 4 model families), 5-metric KS + `p`-value + Median-shift drift diagnostics, and thread-safe merged observability logs.
- **CI/CD & End-to-End Verification (`test_pipeline.py`, `.github/workflows/`):** Automated hourly ingestion (`feature_pipeline.yml` with `TEAM_WEBHOOK_URL`), daily training (`training_pipeline.yml`), 4-hour Playwright keep-awake (`keep_awake.yml`), and push/PR CI verification (`ci_tests.yml`) with **8/8 verification suites passing** (including SHAP additivity checks, parallel LangGraph assertions, Pydantic compliance checks, and tool-calling Copilot tests) and zero `AppTest` exceptions.
