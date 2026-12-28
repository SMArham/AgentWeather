<div align="center">

# 🌦️ AgentWeather

### Autonomous Multi-Metric Weather & Air Quality Forecasting System — New York City

*10Pearls SHINE Internship Program · Cohort 10 (Data Science Track)*

[![Live Dashboard](https://img.shields.io/badge/Live%20Dashboard-Streamlit%20Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://agentweather1001.streamlit.app/)
[![Final Report](https://img.shields.io/badge/Final%20Report-.docx%20Download-2B579A?style=for-the-badge&logo=microsoftword&logoColor=white)](AgentWeather_Final_Report.docx)
[![CI Status](https://img.shields.io/github/actions/workflow/status/SMArham/AgentWeather/ci_tests.yml?branch=main&style=for-the-badge&label=CI%20Tests)](https://github.com/SMArham/AgentWeather/actions/workflows/ci_tests.yml)
[![Hourly Pipeline](https://img.shields.io/github/actions/workflow/status/SMArham/AgentWeather/feature_pipeline.yml?branch=main&style=for-the-badge&label=Hourly%20Pipeline)](https://github.com/SMArham/AgentWeather/actions/workflows/feature_pipeline.yml)

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Feature Store](https://img.shields.io/badge/Hopsworks-Feature%20Store%20v5%20%26%20MR-00B894)](https://www.hopsworks.ai/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph%20Parallel-6D28D9)](https://langchain-ai.github.io/langgraph/)
[![Groq LLM](https://img.shields.io/badge/LLM-Groq%20gpt--oss--120b-0D9488)](https://groq.com/)
[![Verification](https://img.shields.io/badge/Verification-8%2F8%20Suites%20Passing-15803D)](test_pipeline.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate)](LICENSE)

[**Launch Live App**](https://agentweather1001.streamlit.app/) · [**Read Final Report (.docx)**](AgentWeather_Final_Report.docx) · [**Architecture**](#-architecture) · [**Benchmarks**](#-model-tournament-results) · [**Agents & Copilot**](#-langgraph-multi-agent--tool-calling-copilot) · [**Quickstart**](#-quickstart--verification)

</div>

---

## ⚡ At a Glance

| Indicator | Live Value | Details |
| :--- | :---: | :--- |
| **Target City** | **New York, USA** | `40.7128° N, -74.0060° W` · Solar physics: `America/New_York` · Display: `PKT (UTC+5)` |
| **Live Dataset (FG v5)** | **`18,038` hrs** | `62` stored columns · `30` ML features · **`0` NaNs · `0` duplicates · `0` imputed rows** (`25 Dec 2026`) |
| **Model Tournament** | **4 Families / 6 Models** | Beats **24h Naive Persistence** on **all 6 metrics** (`5/6` strict Diebold-Mariano `p < 0.05`) |
| **Sensor Guardrail** | **`≤ 3.0 h` Freshness** | Rejects stale WAQI `time.iso` / OpenWeather `dt` & `"-"` glitches → fixed `Open-Meteo` backup |
| **LLM Grounding** | **Temp `0.20–0.25`** | Fixed `ChatPromptTemplate` + Pydantic schemas + Compliance Critic (`0–100`) + deterministic fallback |
| **Cloud Cost Efficiency** | **`$0.25 / $10`** | Hopsworks Free-tier (`eu-west`) **~2.5%** monthly spend across 20 days of hourly automation |
| **Code Hygiene** | **0 Dead Code** | AST-verified `0` unused imports, `0` dead top-level functions, `8/8` test suites passing |

> **Design Principle:** *ML models produce every number. The LLM only synthesizes concise, unit-safe narrative strictly from verified telemetry and `@tool` outputs—never guessing forecasts.*

---

## 🧭 What Can You Explore? (Interactive Dashboard Tabs)

| Tab | What It Shows | Key Feature |
| :--- | :--- | :--- |
| **1. Forecast & Briefings** | 6 equal-height aligned KPI cards, live PKT clock, TV-style weather briefing, SHAP-driven hazard alerts, `+1h..+24h` PCHIP trajectory (`±1×RMSE` cones) | Collapsible **5-tool Weather Copilot** + CSV export |
| **2. Model Tournament** | Champion vs. 24h Naive across all 6 metrics, Fit Ratio, 3-fold TS-CV, DM HAC significance pills, 68%/95% PI coverage, Registry status | Per-metric 6-candidate breakdown & `+1h..+24h` anchor decay |
| **3. EDA & Explainability** | 2-year five-number stats, IQR, skewness, Pearson/Spearman toggle, monthly boxplots, 2×3 NY-local diurnal/seasonal curves, ACF (`1h..48h`), ANOVA/Kruskal | **Family-native SHAP**: Global Bar, Additive Waterfall, Beeswarm & Dependence |
| **4. Drift & Observability** | 7d vs. 30d KS drift (`thr=0.65`), 48h rolling residual ratio (`thr=1.50`), Drift Events, Agent Call Log, unified **`Failed API & Agent Calls`** | Safe **Simulation Lab** (alerts, drift & LLM outage tests) |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A["OpenWeather + AQICN (idx:3309)\n+ Open-Meteo Archive & Backup"] --> B["feature_pipeline.py\n>3h Freshness · UTC Floor\nQC · Tiered Imputation"]
    B --> C[("Hopsworks FG v5\n18,038+ Clean Rows\n62 Columns · 0 NaNs")]
    C --> D["training_pipeline.py\n4 Families × 6 Candidates\n70/15/15 Split · DM Test"]
    D --> E[("Model Registry & Logs\n0.5% Gate · Quota Guard\nobservability_logs:v1")]
    E --> F["LangGraph StateGraph\nConditional + Parallel Fan-Out"]
    F --> G["Streamlit Cloud Dashboard\nagentweather1001.streamlit.app"]
    B -.->|"Outage / Stale"| H["Provenance & Failure Bus\nbootstrap/ + cache/ Fallback"]
    H -.-> G
```

<details>
<summary><b>🔍 Click to expand: Fixed Data Sources, &gt;3h Staleness Guard &amp; Imputation Benchmark</b></summary>

<br>

Sources **never swap silently** when healthy. Every metric follows one fixed priority order across history and hourly jobs, logs per-hour provenance (`source_provenance`), and excludes simulated readings from training history.

| Data Stream | 2-Year Historical Archive | Live Primary Source | Fixed Backup (Outage Only) | Health & Freshness Gate |
| :--- | :--- | :--- | :--- | :--- |
| **Temp, Humidity, Precip (mm), Wind** | Open-Meteo Archive (`ERA5`, 180d chunks) | OpenWeather API (`metric`, 8s timeout) | Open-Meteo Forecast (keyless) | `HTTP 200`, UTC `dt` age ≤ `3.0 h`, physical bounds |
| **US AQI** | Open-Meteo Air Quality (`us_aqi`) | AQICN / WAQI (`idx:3309`, 8s timeout) | Open-Meteo Air Quality (`us_aqi`) | `status == "ok"`, `aqi != "-"`, `(0, 500]`, `time.iso` ≤ `3.0 h` |
| **UV Index** | Open-Meteo Air Quality (`uv_index`) | Open-Meteo Live (same source) | Gap-flagged / imputed | NY night (`22:00–04:00 EST`) `UV > 1.0` nullified |
| **Rain Probability (%)** | Derived target | Deterministic (`forecast_agent.py`) | — | Bounded `[0, 100]%` from predicted precip & humidity |

**Tiered Imputation & Target Exclusion (`feature_pipeline.py`):**
- **1–3h short gaps:** Linear interpolation (**log-scale `log1p/expm1` for AQI**, **circular `sin/cos` for wind direction**)
- **4–24h medium gaps:** Strictly causal **same hour yesterday (`shift(24)`)**
- **`> 24h` long gaps:** Never fabricated — left `NaN` and dropped before training
- **Zero target leakage:** Rows with `target_is_imputed == 1` are strictly excluded during `T+24h` training

| Mask-and-Impute Validation Scenario | Hours | RMSE | MAE | Key Insight |
| :--- | :---: | :---: | :---: | :--- |
| **1–3h Short Gaps — AQI (Log-Scale)** | 60 | **`7.843`** | `5.512` | `R² = 0.967` (Linear RMSE: `7.538`) |
| **1–3h Short Gaps — Temperature (°C)** | 60 | **`0.641`** | `0.533` | Sub-1°C error across short outages |
| **4–24h Medium Gaps — AQI (`shift(24)`)** | 36 | **`36.372`** | `27.556` | Justifies prioritizing live backup ahead of interpolation |
| **High-AQI Alert Peaks (`true >= 140`)** | 24 | **`11.188`** | `10.263` | Bias `-10.263` · Strict `≥140` Recall **`54.2%`** · Near-Alert (`≥125`) **`100.0%`** |

</details>

---

## 🏆 Model Tournament Results

Each metric independently competes **6 candidates across 4 model families** — **Statistical** (contiguous 1h `SARIMAX(1,0,1)` w/ multi-season PCA), **Classical ML** (`RidgeCV`, `RandomForest`, `HistGradientBoosting`), **Deep Learning** (24h sliding-sequence `PyTorch LSTM` w/ AdamW & early stopping), and **Hybrid Ensemble** (`RidgeBoostingEnsemble`: 50% `RidgeCV` + 50% `HistGB`) — on a chronological **70% Train / 15% Validation / 15% Test** split (`17,869` clean rows in the `18 Dec 2026` training snapshot, `0` imputed targets):

| Metric | Champion Model | Val RMSE (Champ / Naive) | Val R² | Test RMSE (Champ / Naive) | Test Adj R² | Fit Ratio | Gain vs. Naive | DM `p`-val · PI (68/95%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Precipitation (mm)** | `Statistical_SARIMAX` | **`0.801`** / `1.192` | `0.009` | **`0.772`** / `1.069` | `-0.024` | `1.30x` | **`+29.4%`**\* | `0.0020` · `95.1% / 97.2%` |
| **Wind Speed (m/s)** | `DeepLearning_LSTM` | **`1.138`** / `1.518` | `0.177` | **`1.420`** / `1.667` | `0.006` | `0.89x` | **`+25.0%`** | `0.0052` · `65.1% / 89.8%` |
| **Humidity (%)** | `Classical_Ridge` | **`15.626`** / `18.910` | `0.426` | **`13.198`** / `15.821` | `0.378` | `1.12x` | **`+17.3%`** | `0.0002` · `76.1% / 98.1%` |
| **US AQI (pts)** | `Ensemble_Ridge_HGB` | **`17.830`** / `21.383` | `0.388` | **`13.000`** / `18.928` | `0.436` | `1.50x` | **`+16.7%`** | `< 0.0001` · `85.3% / 98.2%` |
| **UV Index (idx)** | `Classical_HistGradientBoosting` | **`0.965`** / `1.140` | `0.836` | **`0.571`** / `0.631` | `0.808` | `1.81x` | **`+15.4%`** | `0.0662`† · `92.9% / 97.6%` |
| **Temperature (°C)** | `Ensemble_Ridge_HGB` | **`3.044`** / `3.421` | `0.669` | **`3.149`** / `3.672` | `0.767` | `1.07x` | **`+11.0%`** | `0.0057` · `70.3% / 94.1%` |

*\*Precipitation retains its prior incumbent metadata gain (`+29.4%`); re-scored directly on the `18 Dec` slice, `0.801` vs `1.192` equals **`+32.8%`** Val gain (`+27.8%` Test gain, `p = 0.0020`). †UV Index beats Naive RMSE (`+15.4%` Val, `+9.5%` Test) with borderline `p = 0.0662` due to lower winter UV variance.*

<details>
<summary><b>📊 Click to expand: Full 6-Candidate Validation RMSE Matrix &amp; 3-Fold TS-CV</b></summary>

<br>

| Metric | SARIMAX | RidgeCV | RandomForest | HistGB | LSTM (24h) | Ens. R+HGB | 24h Naive | 3-Fold TS-CV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Precipitation (mm)** | **`0.839`** | `0.849` | `0.854` | `0.867` | `0.851` | `0.853` | `1.192` | `0.602 ± 0.145` |
| **Wind Speed (m/s)** | `1.360` | `1.170` | `1.168` | `1.189` | **`1.147`** | `1.162` | `1.518` | `1.456 ± 0.007` |
| **Humidity (%)** | `18.956` | **`15.626`** | `15.970` | `16.664` | `16.625` | `15.893` | `18.910` | `18.764 ± 6.479` |
| **US AQI (pts)** | `25.820` | `18.268` | `18.889` | `19.747` | `23.167` | **`17.907`** | `21.383` | `20.806 ± 4.272` |
| **UV Index (idx)** | `1.658` | `1.051` | `1.001` | **`0.972`** | `0.985` | `0.977` | `1.140` | `0.746 ± 0.237` |
| **Temperature (°C)** | `15.163` | `3.122` | `3.412` | `3.207` | `3.183` | **`3.044`** | `3.421` | `3.990 ± 0.614` |

> **Why Registry Gate = `0.5%`?** A candidate replaces the registered Hopsworks incumbent only when `val_rmse < incumbent_rmse × 0.995` (`MIN_IMPROVEMENT_FACTOR = 0.995`), preventing model churn on noise and protecting Hopsworks' 100-model free-tier quota. Thirty separate leak-free `RidgeCV` anchors (`+1h, +3h, +6h, +12h, +18h × 6 metrics`) power the smooth PCHIP hourly curve.

</details>

<details>
<summary><b>🔬 Click to expand: 2-Year EDA Highlights &amp; Family-Native SHAP Routing</b></summary>

<br>

- **Empirical Distributions (`18,038` hrs):** Temp `12.54 ± 10.86 °C` (`-18.3` to `40.7`), Humidity `67.24 ± 18.54%`, US AQI `59.4 ± 21.74` (max `203.0`), UV `0.95 ± 1.70`, Wind `2.71 ± 1.46 m/s`, Precip `0.14 ± 0.69 mm` (skew **`10.31`**, `IQR = 0.0`).
- **24h Lag ACF:** Temp `0.924`, UV `0.892`, Humidity `0.526`, AQI `0.519`, Wind `0.255`, Precip **`0.001`** (explaining negative Naive R² on rain and wind).
- **Hypothesis Tests (ANOVA `F` + Kruskal-Wallis `H`):** `5/6` metrics significant for **both** seasonal and diurnal cycles (`p < 1e-4`); Precipitation significant seasonally (`F = 8.98`, `H = 190.64`, `p < 1e-4`).
- **Exact Native SHAP (`explainability.py`, additivity error `< 0.05`):**
  - `Ensemble_Ridge_HGB` → `0.5 × LinearExplainer + 0.5 × TreeExplainer`
  - `HistGB` / `RandomForest` → `shap.TreeExplainer`
  - `RidgeCV` → `shap.LinearExplainer`
  - `PyTorch LSTM` → `shap.GradientExplainer` over `(batch, 24, F)` sequence tensors
  - `SARIMAX PCA` → Exact analytical PCA linear weights

</details>

---

## 🤖 LangGraph Multi-Agent & Tool-Calling Copilot

```mermaid
flowchart LR
    FA["ForecastAgent\nMR Champions + Schema Check\n24h PCHIP + ±1×RMSE"] --> AA["AlertAgent\n6 Hazard Rules + SHAP\nGroq AlertSummary (0.20)"]
    AA -->|"Alerts / 00,08,20 PKT / Force"| WR["WeatherReportAgent\nPydantic Schema (0.25)\nCompliance Critic (0–100)"]
    AA -->|"Quiet Hour"| CF["carry_forward_report\nReuses Cached Briefing"]
    AA -->|"Parallel Fan-Out"| DA["DriftAgent\nKS (0.65) + 48h Residual (1.50)\nWebhook + 12h Cooldown"]
    WR --> END(["END · operator.add Reducer"])
    CF --> END
    DA --> END
    DA -.->|"Breach (>12h)"| RT["training_pipeline.py"]
```

- **Low-Temperature Fixed Prompts:** Neither `AlertAgent` nor `WeatherReportAgent` rewrites prompts dynamically—each uses one fixed `ChatPromptTemplate` with `openai/gpt-oss-120b` (`temp=0.20–0.25`), Pydantic JSON Schema validation, unit-preservation checks (blocks `km/h` & HTML), and deterministic fallback rendering.
- **Interactive 5-Tool Copilot (`copilot_agent.py`):** Answer natural-language questions right inside Tab 1 using isolated `ContextVar` session state, bounded memory, HTML sanitization, and zero-LLM deterministic tool fallback:
  1. `get_live_forecast_tool` — exact 24h KPIs, `±RMSE` uncertainty, and active alerts
  2. `get_shap_explainability_tool` — `E[f(x)] → f(x)` and top 5 signed local SHAP drivers
  3. `get_model_tournament_tool` — Champion vs. 24h Naive validation & test scores
  4. `query_telemetry_and_drift_tool` — recent 48h history, KS stats, residual ratio & failures
  5. `get_seasonal_summary_tool` — 12-month seasonal averages across all 6 metrics

---

## 🛡️ Resilience, CI/CD & Root-Cause Fixes

<details>
<summary><b>⚙️ Click to expand: 4 Automated GitHub Actions Workflows (Least-Privilege)</b></summary>

<br>

Every workflow runs on ephemeral `ubuntu-latest` cloud runners with `permissions: contents: read` and `15 min` job timeouts. Streamlit Community Cloud independently auto-deploys `app.py` on pushes to `main`.

| Workflow | Trigger | What It Does |
| :--- | :--- | :--- |
| [`ci_tests.yml`](.github/workflows/ci_tests.yml) | Push / PR → `main` | `py_compile` (15 modules), pipeline check, **8/8 `test_pipeline.py`** |
| [`feature_pipeline.yml`](.github/workflows/feature_pipeline.yml) | Hourly (`0 * * * *`) | OpenWeather + AQICN + Open-Meteo (`>3h` guard) → FG v5 → `graph.py --hourly-schedule` |
| [`training_pipeline.yml`](.github/workflows/training_pipeline.yml) | Daily (`0 19 * * *`) / Drift | 4 families × 6 metrics, `0.5%` gate, MR + 30 anchor sync |
| [`keep_awake.yml`](.github/workflows/keep_awake.yml) | Every 2h (`17 */2 * * *`) | Off-peak Playwright ping keeps live Streamlit URL awake (<12h sleep limit) |

</details>

<details>
<summary><b>🛠️ Click to expand: 6 High-Impact Bugs Diagnosed &amp; Permanently Fixed</b></summary>

<br>

1. **10-Hour Solar UV Phase Inversion** — Fixed diurnal physics computing New York UV on `PKT (UTC+5)` instead of `America/New_York (UTC-5)` + upgraded to PCHIP ML anchors (`NY midnight UV == 0.0`).
2. **Degenerate LSTM (`seq_len=1`) & 13h SARIMAX Stride** — Upgraded to true 24h sliding sequences `(batch, 24, F)` with early stopping and contiguous 1h PCA `SARIMAX(1,0,1)`.
3. **Stale Sensor & Silent Failover Risk** — Added `MAX_SENSOR_STALE_HOURS = 3.0` (`time.iso` / `dt`), `"-"` glitch rejection, `source_provenance` audit, and `drift_log` outage entries.
4. **Hopsworks Arrow Flight Hangs & Deadlocks** — Added 25s/45s daemon timeouts, `threading.RLock()`, 60s circuit-breaker cooldown, and compressed `bootstrap/` warm-start cache (`1.91 MB`).
5. **Hot-Reload `ImportError` & Model-Report Sync** — Added ordered `sys.modules` hot-reload guard + atomic incumbent validation & `0.5%` promotion gate.
6. **Unit Hallucinations, Dead Code & UI Alignment** — Added deterministic metric rendering + Compliance Critic, equal-height KPI cards, unified `FAILED_FALLBACK` observability (9 sources/agents), and removed all dead code & raw JSON clutter.

</details>

---

## 📁 Repository Map

| Module | Responsibility |
| :--- | :--- |
| [`feature_pipeline.py`](feature_pipeline.py) | Open-Meteo 180d backfill, fixed-priority fetch, `>3h` guard, QC, tiered imputation & peak validation |
| [`training_pipeline.py`](training_pipeline.py) | 70/15/15 training, 4 families × 6 models, TS-CV, DM HAC test, `0.5%` MR gate & 30 anchors |
| [`models_zoo.py`](models_zoo.py) | `SarimaxForecaster`, 24h sequence `PyTorchLSTMRegressor` & `RidgeBoostingEnsemble` |
| [`graph.py`](graph.py) / [`state.py`](state.py) | Hybrid conditional + parallel LangGraph `StateGraph` with `Annotated` reducers |
| [`forecast_agent.py`](forecast_agent.py) | MR sync, schema parity check, multi-horizon ML PCHIP trajectory & `±1×RMSE` bands |
| [`alert_agent.py`](alert_agent.py) | 6-metric hazard rules + SHAP drivers + `AlertSummarySchema` Groq synthesis |
| [`weather_report_agent.py`](weather_report_agent.py) | Fixed `_REPORT_PROMPT`, `WeatherReportSchema`, Compliance Critic & fallback |
| [`copilot_agent.py`](copilot_agent.py) | 5-tool `@tool` Copilot with `ContextVar` isolation & zero-LLM fallback |
| [`drift_agent.py`](drift_agent.py) | 5-metric KS + 48h residual drift, `TEAM_WEBHOOK_URL` & 12h retrain cooldown |
| [`eda.py`](eda.py) / [`explainability.py`](explainability.py) | 2y EDA (IQR, Spearman, ACF, ANOVA/Kruskal) & family-native Global/Local SHAP |
| [`app.py`](app.py) / [`utils.py`](utils.py) | 4-tab Streamlit UI, hot-reload guard, circuit-breaker & sanitized JSONL/cloud logs |
| [`test_pipeline.py`](test_pipeline.py) | 8-suite verification harness (mocked staleness/outages, CRUD, SHAP, LangGraph, Copilot) |
| [`AgentWeather_Final_Report.docx`](AgentWeather_Final_Report.docx) | Complete 10Pearls SHINE Cohort 10 executive technical report (25 live figures, 13 tables) |

---

## 🚀 Quickstart & Verification

```bash
git clone https://github.com/SMArham/AgentWeather.git
cd AgentWeather
pip install -r requirements.txt
```

Configure `.env` (or Streamlit Cloud / GitHub Actions secrets):

```env
# Required
HOPSWORKS_API_KEY=...
HOPSWORKS_PROJECT_NAME=Agent_Weather1
HOPSWORKS_HOST=eu-west.cloud.hopsworks.ai
OPENWEATHER_API_KEY=...
AQICN_API_TOKEN=...
GROQ_API_KEY=...

# Optional
LANGSMITH_API_KEY=...
TEAM_WEBHOOK_URL=...
```

Run end-to-end:

```bash
python feature_pipeline.py     # Ingest, align, QC & sync Hopsworks FG v5
python training_pipeline.py    # Run 4-family tournament & 30 anchor models
python test_pipeline.py        # Execute all 8/8 verification suites
streamlit run app.py           # Launch 4-tab interactive dashboard
```

---

<div align="center">

**Built by [Syed Muhammad Arham](https://github.com/SMArham)** (`syedmuhammadarham`) · 10Pearls SHINE Internship Cohort 10  
[Live Dashboard](https://agentweather1001.streamlit.app/) · [Final Report (.docx)](AgentWeather_Final_Report.docx) · [GitHub Actions](https://github.com/SMArham/AgentWeather/actions)

</div>
