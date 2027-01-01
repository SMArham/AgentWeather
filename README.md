# AgentWeather

An automated, serverless multi-metric weather and air-quality forecasting system for **New York City** (`40.7128° N, -74.0060° W`), forecasting six environmental metrics 24 hours ahead (plus an hourly `+1h..+24h` trajectory) using Hopsworks Cloud, a four-family ML tournament, family-native SHAP explainability, hybrid LangGraph multi-agent orchestration, and a live Streamlit dashboard.

*10Pearls SHINE Internship Program — Cohort 10 (Data Science Track)*

**Live Dashboard:** https://agentweather1001.streamlit.app/  
**Technical Report & Engineering Journey (PDF):** [AgentWeather_Final_Report.pdf](AgentWeather_Final_Report.pdf)  
**Automated Pipelines:** https://github.com/SMArham/AgentWeather/actions

![CI](https://img.shields.io/github/actions/workflow/status/SMArham/AgentWeather/ci_tests.yml?branch=main&style=flat-square&label=CI)
![Hourly Pipeline](https://img.shields.io/github/actions/workflow/status/SMArham/AgentWeather/feature_pipeline.yml?branch=main&style=flat-square&label=Hourly%20Pipeline)
![Training Pipeline](https://img.shields.io/github/actions/workflow/status/SMArham/AgentWeather/training_pipeline.yml?branch=main&style=flat-square&label=Training)
![Keep Awake](https://img.shields.io/github/actions/workflow/status/SMArham/AgentWeather/keep_awake.yml?branch=main&style=flat-square&label=Keep%20Awake)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-334155?style=flat-square)

---

## Project Overview

AgentWeather solves the gap between static weather notebooks and an operational ML system. Every hour, automated workflows fetch live New York weather and air-quality observations, enforce sensor freshness checks, align timestamps to UTC, update the Hopsworks Feature Store, run a hybrid LangGraph multi-agent cycle, and refresh the deployed dashboard.

- **Timezone separation:** Data ingestion, joins, and lags run in `UTC`; solar UV and diurnal physics run in `America/New_York`; dashboard cards, briefings, and audit logs display `PKT (UTC+5)`.
- **Forecast targets:** US AQI, Temperature (°C), Precipitation (mm & rain probability %), Relative Humidity (%), UV Index, and Wind Speed (m/s) & Direction (°).
- **Strict grounding:** Trained ML models produce every numeric prediction. The LLM (`openai/gpt-oss-120b` via Groq at temperature `0.20–0.25`) only formats unit-locked briefings, hazard summaries, and tool-grounded answers.
- **Fault tolerance:** Fixed primary-to-backup data sources, `<= 3.0 h` staleness checks, local warm-start fallbacks (`bootstrap/`), deterministic rule/report templates, and unified `FAILED_FALLBACK` observability.

### Live System Metrics

| Component | Current Status |
| :--- | :--- |
| **Feature Store (`agent_weather_features:v5`)** | `18,038` clean hourly rows (`62` cols, `30` ML features, `0` NaNs, `0` duplicates, `0` imputed rows) |
| **Model Registry (`Agent_Weather1`)** | `7` registered artifacts (`v12–v27`): 6 champion models + `agentweather_training_report` |
| **Model Tournament (vs. 24h Naive)** | Beats baseline on **all 6 metrics** (`+11.0%` to `+29.4%` Val; `5/6` strict DM `p < 0.05`) |
| **LangSmith Tracing (`weather-agent`)** | `52` succeeded, `0` failed (7d) · `129` traces (14d) · `4s` P50 latency · `$0.02` 7d LLM spend |
| **Hopsworks Billing (`eu-west`)** | Free tier active · `$0.25` used of `$10` monthly credit (`2.5%` utilization) |
| **Verification & Hygiene** | `8/8` automated test suites passing · `0` unused imports · `0` dead top-level functions |

---

## System Architecture

```mermaid
flowchart LR
    A["OpenWeather + AQICN (idx:3309)\n+ Open-Meteo Archive & Backup"] --> B["feature_pipeline.py\n3h Freshness · UTC Floor\nQC · Tiered Imputation"]
    B --> C[("Hopsworks FG v5\n18,038+ Clean Rows\n62 Cols · 0 NaNs")]
    C --> D["training_pipeline.py\n4 Families x 6 Models\n70/15/15 Split · DM Test"]
    D --> E[("Model Registry (v12-v27)\n0.5% Gate · Quota Guard\nobservability_logs:v1")]
    E --> F["LangGraph StateGraph\nConditional + Parallel Fan-Out"]
    F --> G["Streamlit Cloud Dashboard\nagentweather1001.streamlit.app"]
    F -.-> H["LangSmith Tracing\n52/52 Succeeded (7d)"]
    B -.->|"Outage / Stale"| I["Provenance & Failure Logs\nbootstrap/ + cache/ Fallback"]
    I -.-> G
```

### Tech Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Ingestion & Data** | OpenWeather, AQICN (`idx:3309`), Open-Meteo (`ERA5` + AQ) | Fixed-priority live observations, 2-year history, keyless backup |
| **Feature Store & Registry** | Hopsworks Cloud (`eu-west`, `Agent_Weather1`) | Online/offline FG `v5`, versioned champions (`v12–v27`), audit logs `v1` |
| **Modeling** | `statsmodels` SARIMAX, `scikit-learn` (RidgeCV, RF, HistGB), PyTorch LSTM, hybrid ensemble | One-model-per-metric selection across 4 distinct families |
| **Explainability & Stats** | Family-native SHAP, SciPy (`ks_2samp`, ANOVA `F`, Kruskal-Wallis `H`) | Global/local attributions, additivity checks, drift & seasonality tests |
| **Multi-Agent & LLM** | LangGraph `StateGraph`, Groq `openai/gpt-oss-120b`, LangSmith | Parallel + conditional workflow, Pydantic schemas, Compliance Critic, 5-tool Copilot |
| **Automation & UI** | GitHub Actions (`ubuntu-latest`), Playwright, Streamlit Community Cloud | Off-peak CI/CD pipelines, keep-awake checks, 4-tab live dashboard |

---

## Dashboard Overview

| Tab | What It Provides |
| :--- | :--- |
| **Forecast & Briefings** | 6 aligned 24h KPI cards, live PKT clock, structured weather briefing, SHAP-attributed hazard alerts, `+1h..+24h` PCHIP trajectory (`±1x RMSE` cones), 5-tool Weather Copilot, and CSV export |
| **Model Tournament** | Champion vs. 24h Naive Persistence scores, Fit Ratio, 3-fold TS-CV, Diebold-Mariano significance, 68%/95% PI coverage, Registry status, and per-metric `+1h..+24h` anchor error decay |
| **EDA & Explainability** | 2-year five-number summary, IQR, skewness, Pearson/Spearman correlation toggle, monthly boxplots, 2x3 NY-local diurnal/seasonal curves, ACF (`1h..48h`), ANOVA/Kruskal tests, and native SHAP plots (Global, Waterfall, Beeswarm, Dependence) |
| **Drift & Observability** | 7d vs. 30d KS drift (`thr=0.65`), 48h rolling residual ratio (`thr=1.50`), Drift Events Log, Agent Call Log, unified `Failed API & Agent Calls` ledger, and isolated Simulation Lab |

---

## Model Performance (`18 Dec 2026` Training Snapshot)

Each metric evaluates **6 candidates across 4 families** on a strict chronological **70% Train / 15% Validation / 15% Held-Out Test** split (`17,869` clean rows at train time, `2,655` rainy hours / `14.86%`, all precipitation predictions clipped at `0.0`, `0` imputed targets included):

| Metric | Champion Model (MR Ver.) | Val RMSE (Champ / Naive) | Val R2 | Test RMSE (Champ / Naive) | Test Adj R2 | Fit Ratio | Gain vs. Naive | DM p-val · PI (68/95%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Precipitation (mm)** | `Statistical_SARIMAX` (`v12`) | **0.801** / 1.192 | 0.009 | **0.772** / 1.069 | -0.024 | 1.30x | **+29.4%\*** | 0.0020 · 95.1% / 97.2% |
| **Wind Speed (m/s)** | `DeepLearning_LSTM` (`v17`) | **1.138** / 1.518 | 0.177 | **1.420** / 1.667 | 0.006 | 0.89x | **+25.0%** | 0.0052 · 65.1% / 89.8% |
| **Humidity (%)** | `Classical_Ridge` (`v18`) | **15.626** / 18.910 | 0.426 | **13.198** / 15.821 | 0.378 | 1.12x | **+17.3%** | 0.0002 · 76.1% / 98.1% |
| **US AQI (pts)** | `Ensemble_Ridge_HGB` (`v15`) | **17.830** / 21.383 | 0.388 | **13.000** / 18.928 | 0.436 | 1.50x | **+16.7%** | < 0.0001 · 85.3% / 98.2% |
| **UV Index (idx)** | `Classical_HistGradientBoosting` (`v14`) | **0.965** / 1.140 | 0.836 | **0.571** / 0.631 | 0.808 | 1.81x | **+15.4%** | 0.0662† · 92.9% / 97.6% |
| **Temperature (°C)** | `Ensemble_Ridge_HGB` (`v23`) | **3.044** / 3.421 | 0.669 | **3.149** / 3.672 | 0.767 | 1.07x | **+11.0%** | 0.0057 · 70.3% / 94.1% |

*\*Precipitation retains its prior incumbent metadata gain (`+29.4%`); re-scored directly on the `18 Dec` slice, `0.801` vs. `1.192` is `+32.8%` Val gain (`+27.8%` Test gain, `p = 0.0020`). †UV Index beats Naive RMSE (`+15.4%` Val, `+9.5%` Test) with borderline `p = 0.0662` due to compressed winter UV variance.*

<details>
<summary><b>All 6 Candidates (Validation RMSE) &amp; 3-Fold TS-CV</b></summary>

<br>

| Metric | SARIMAX (1h) | RidgeCV | RandomForest | HistGB | LSTM (24h) | Ens. R+HGB | 24h Naive | 3-Fold TS-CV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Precipitation (mm)** | **0.839** | 0.849 | 0.854 | 0.867 | 0.851 | 0.853 | 1.192 | 0.602 ± 0.145 |
| **Wind Speed (m/s)** | 1.360 | 1.170 | 1.168 | 1.189 | **1.147** | 1.162 | 1.518 | 1.456 ± 0.007 |
| **Humidity (%)** | 18.956 | **15.626** | 15.970 | 16.664 | 16.625 | 15.893 | 18.910 | 18.764 ± 6.479 |
| **US AQI (pts)** | 25.820 | 18.268 | 18.889 | 19.747 | 23.167 | **17.907** | 21.383 | 20.806 ± 4.272 |
| **UV Index (idx)** | 1.658 | 1.051 | 1.001 | **0.972** | 0.985 | 0.977 | 1.140 | 0.746 ± 0.237 |
| **Temperature (°C)** | 15.163 | 3.122 | 3.412 | 3.207 | 3.183 | **3.044** | 3.421 | 3.990 ± 0.614 |

A new candidate replaces the registered Hopsworks incumbent only when `val_rmse < incumbent_rmse * 0.995`, preventing noise-driven model churn against the free-tier quota. Thirty separate `RidgeCV` anchor models (`+1h, +3h, +6h, +12h, +18h x 6 metrics`) drive the hourly PCHIP curve.

</details>

<details>
<summary><b>Data Sources, Freshness Guard &amp; Tiered Imputation</b></summary>

<br>

Each stream uses one fixed priority order across history and hourly runs (no silent source swaps when healthy). Simulated readings never enter training history.

| Stream | 2-Year History | Live Primary | Fixed Backup (Outage Only) | Validation Gate |
| :--- | :--- | :--- | :--- | :--- |
| **Temp, Humidity, Precip, Wind** | Open-Meteo Archive (`ERA5`, 180d chunks) | OpenWeather (`metric`, 8s) | Open-Meteo Forecast | `HTTP 200`, UTC `dt <= 3.0 h`, bounds |
| **US AQI** | Open-Meteo Air Quality (`us_aqi`) | AQICN (`idx:3309`, 8s) | Open-Meteo Air Quality | `status == "ok"`, `aqi != "-"`, `time.iso <= 3.0 h` |
| **UV Index** | Open-Meteo Air Quality (`uv_index`) | Open-Meteo Live | Gap-flagged / imputed | NY night (`22:00–04:00 EST`) `UV > 1.0` nullified |
| **Rain Probability (%)** | Derived target | Deterministic (`forecast_agent.py`) | — | Bounded `[0, 100]%` from precip & humidity |

- **1–3h short gaps:** Linear interpolation (`log1p/expm1` for AQI, circular `sin/cos` for wind) — AQI RMSE `7.843` (`R2 = 0.967`), Temp RMSE `0.641 °C`.
- **4–24h medium gaps:** Causal same-hour-yesterday (`shift(24)`) — AQI RMSE `36.372`.
- **`> 24h` long gaps:** Left `NaN` and dropped; imputed targets (`target_is_imputed == 1`) are never trained on.
- **Peak check (`AQI >= 140`, `n=24`):** RMSE `11.188`, bias `-10.263`, strict `>=140` recall `54.2%`, near-alert (`>=125`) recall `100.0%`.
- **Limitation:** Historical Open-Meteo archive records do not include first-publication timestamps; live sensor delay is monitored directly via `aqicn_age_minutes` and UTC `dt`.

</details>

<details>
<summary><b>2-Year EDA &amp; Family-Native SHAP Routing</b></summary>

<br>

- **Distributions (`18,038` hrs):** Temp `12.54 ± 10.86 °C`, Humidity `67.24 ± 18.54%`, US AQI `59.4 ± 21.74` (max `203.0`), UV `0.95 ± 1.70`, Wind `2.71 ± 1.46 m/s`, Precip `0.14 ± 0.69 mm` (skew `10.31`, IQR `0.0`).
- **24h Lag ACF:** Temp `0.924`, UV `0.892`, Humidity `0.526`, AQI `0.519`, Wind `0.255`, Precip `0.001`.
- **ANOVA F / Kruskal-Wallis H:** `5/6` metrics significant for both seasonal and diurnal cycles (`p < 1e-4`); Precipitation seasonal significant (`F = 8.98`, `H = 190.64`, `p < 1e-4`).
- **Native SHAP (`explainability.py`, additivity error `< 0.05`):** `Ensemble_Ridge_HGB` (`0.5 * Linear + 0.5 * Tree`), `HistGB/RF` (`TreeExplainer`), `RidgeCV` (`LinearExplainer`), `PyTorch LSTM` (`GradientExplainer` over `(batch, 24, F)`), and `SARIMAX` (PCA linear weights).

</details>

---

## Multi-Agent Reasoning (LangGraph)

```mermaid
flowchart LR
    FA["ForecastAgent\nMR Champions + Schema Check\n24h PCHIP + ±1xRMSE"] --> AA["AlertAgent\n6 Hazard Rules + SHAP\nAlertSummary (temp 0.20)"]
    AA -->|"Alerts / 00,08,20 PKT / Force"| WR["WeatherReportAgent\nPydantic Schema (temp 0.25)\nCompliance Critic (0-100)"]
    AA -->|"Quiet Hour"| CF["carry_forward_report\nReuses Cached Briefing"]
    AA -->|"Parallel Fan-Out"| DA["DriftAgent\nKS (0.65) + 48h Residual (1.50)\nWebhook + 12h Cooldown"]
    WR --> END(["END · operator.add Reducer"])
    CF --> END
    DA --> END
    DA -.->|"Breach (>12h)"| RT["training_pipeline.py"]
```

- **Grounded LLM outputs:** Fixed `ChatPromptTemplate` prompts with Groq `openai/gpt-oss-120b` (`temp 0.20–0.25`), Pydantic JSON schemas, deterministic unit formatting (blocks `km/h` and HTML), Compliance Critic (`< 60` rejected), and deterministic fallbacks logged as `FAILED_FALLBACK`.
- **5-Tool Weather Copilot (`copilot_agent.py`):** Per-session `ContextVar` isolation, HTML sanitization, bounded memory, and zero-LLM deterministic fallback across `get_live_forecast_tool`, `get_shap_explainability_tool`, `get_model_tournament_tool`, `query_telemetry_and_drift_tool`, and `get_seasonal_summary_tool`.

---

## Automation & Key Challenges Resolved

All scheduled workflows run on **off-peak minutes** on ephemeral `ubuntu-latest` runners with least-privilege `permissions: contents: read` and manual `workflow_dispatch` support:

| Workflow | Schedule / Trigger | Purpose |
| :--- | :--- | :--- |
| [`ci_tests.yml`](.github/workflows/ci_tests.yml) | Push / PR to `main` | `py_compile` (15 modules), pipeline check, `8/8` `test_pipeline.py` |
| [`feature_pipeline.yml`](.github/workflows/feature_pipeline.yml) | Hourly (`17 * * * *`) | OpenWeather + AQICN + Open-Meteo (`>3h` guard), FG `v5` upsert, `graph.py --hourly-schedule` |
| [`training_pipeline.yml`](.github/workflows/training_pipeline.yml) | Daily (`23 19 * * *`) / Drift | 4 families x 6 metrics, `0.5%` gate, MR + 30 anchor sync |
| [`keep_awake.yml`](.github/workflows/keep_awake.yml) | Every 2h (`17 */2 * * *`) | Off-peak Playwright wake & health check (6 KPIs, 4 tabs) |

<details>
<summary><b>7 Engineering Issues Diagnosed &amp; Fixed</b></summary>

<br>

1. **10-Hour Solar UV Phase Inversion** — Separated `UTC` (joins/lags), `America/New_York` (solar physics), and `PKT` (display) so NY midnight UV is strictly `0.0`.
2. **Shallow LSTM (`seq_len=1`) & 13h SARIMAX Stride** — Rebuilt as 24h sliding sequences `(batch, 24, F)` with early stopping and contiguous 1h PCA `SARIMAX(1,0,1)`.
3. **Stale Sensor & Silent Failover Risk** — Fixed primary-to-backup priority, `MAX_SENSOR_STALE_HOURS = 3.0`, `"-"` glitch rejection, provenance ledger, and `drift_log` outage tracking.
4. **Hopsworks Arrow Flight Hangs & Quotas** — 25s/45s daemon timeouts, `threading.RLock()`, 60s circuit-breaker, `0.5%` gate, and compressed `1.91 MB` `bootstrap/` warm-start cache.
5. **Hot-Reload Crashes & Legacy SQLite** — Ordered `sys.modules` reload guard, full SQLite removal (`086afae`), zero dead code, and aligned KPI cards.
6. **LLM Unit Hallucinations** — Deterministic metric rendering, low-temp fixed prompts, Pydantic schemas, Compliance Critic, and unified `FAILED_FALLBACK` logs across 9 sources/agents.
7. **GitHub Actions `:00` Cron Lag (`28 Dec 2026`)** — `0 */4 * * *` slipped to a `12h 39m` gap and triggered Streamlit sleep; moved all 3 scheduled workflows to off-peak minutes (`17 * * * *`, `23 19 * * *`, `17 */2 * * *`).

</details>

---

## Repository Structure

| Path | Responsibility |
| :--- | :--- |
| [`feature_pipeline.py`](feature_pipeline.py) | 180d Open-Meteo backfill, fixed-priority fetch, `>3h` guard, QC, tiered imputation, peak validation |
| [`training_pipeline.py`](training_pipeline.py) | 70/15/15 split, 4 families x 6 models, TS-CV, DM HAC test, `0.5%` gate, 30 anchors |
| [`models_zoo.py`](models_zoo.py) | `SarimaxForecaster`, 24h sequence `PyTorchLSTMRegressor`, `RidgeBoostingEnsemble` |
| [`graph.py`](graph.py) / [`state.py`](state.py) | Hybrid conditional + parallel LangGraph `StateGraph` with `operator.add` reducer |
| [`forecast_agent.py`](forecast_agent.py) | MR sync, schema parity check, PCHIP trajectory, `±1x RMSE` cones |
| [`alert_agent.py`](alert_agent.py) | 6-metric hazard rules, SHAP drivers, `AlertSummarySchema` Groq synthesis |
| [`weather_report_agent.py`](weather_report_agent.py) | Fixed `_REPORT_PROMPT`, `WeatherReportSchema`, Compliance Critic, fallback |
| [`copilot_agent.py`](copilot_agent.py) | 5-tool `@tool` Copilot with `ContextVar` isolation & offline fallback |
| [`drift_agent.py`](drift_agent.py) | 5-metric KS + 48h residual drift, optional webhook, 12h retrain cooldown |
| [`eda.py`](eda.py) / [`explainability.py`](explainability.py) | 2y EDA (IQR, Spearman, ACF, ANOVA/Kruskal) & family-native SHAP |
| [`app.py`](app.py) / [`utils.py`](utils.py) | 4-tab Streamlit UI, hot-reload guard, circuit-breaker, sanitized logs |
| [`test_pipeline.py`](test_pipeline.py) | 8-suite verification harness |
| [`bootstrap/`](bootstrap) / [`.github/workflows/`](.github/workflows) | Compressed `1.91 MB` warm-start snapshot + 4 CI/CD workflows |
| [`AgentWeather_Final_Report.pdf`](AgentWeather_Final_Report.pdf) | Complete bordered technical & engineering-journey report (PDF, 29 figures) |

---

## Local Run

```bash
git clone https://github.com/SMArham/AgentWeather.git
cd AgentWeather
pip install -r requirements.txt
python test_pipeline.py
streamlit run app.py
```

*Runtime credentials are supplied securely through local environment configuration, Streamlit Cloud Secrets, and GitHub Actions Secrets — never committed to Git.*

---

**Author:** Syed Muhammad Arham (`SMArham`) · 10Pearls SHINE Internship Cohort 10 · [MIT License](LICENSE)
