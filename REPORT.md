# AgentWeather — Final Technical Report
**10Pearls SHINE Internship Program — Cohort 10 (Data Science Track)**  
**Author:** Syed Muhammad Arham (`syedmuhammadarham`)  
**Repository:** [https://github.com/SMArham/AgentWeather](https://github.com/SMArham/AgentWeather)

---

## 1. Data Sources & Collection Strategy
- **Historical Backfill (2 Years / 17,521 Hourly Rows):** Sourced from the keyless **Open-Meteo Historical Weather & Air Quality Archive** (`2024-12-01` to `2026-12-01`) for New York (`40.7128° N, -74.0060° W`), with full multi-city support including Karachi (`24.8607° N, 67.0011° E`).
- **Live Hourly Ingestion:** Uses OpenWeather, AQICN, and Open-Meteo Live APIs.
- **Training-Serving Skew Mitigation:** Open-Meteo serves as the primary backbone across both historical training and live serving when API tokens are absent or inconsistent, eliminating sensor-offset drift.

---

## 2. Missing Value Imputation & Feature Engineering
- **Imputation Strategy:** Short sensor gaps ($\le 3\text{ hours}$) are filled via **linear time interpolation**, while boundary/extended gaps are handled via forward-fill followed by backward-fill (`ffill().bfill()`), resulting in **0 NaNs** across 17,521 records.
- **Engineered Features (26 Total Columns):**
  - Cyclical temporal encodings (`sin_hour`, `cos_hour`, `day_of_week`, `month`).
  - Orthogonal **Wind Vector Decomposition** (`wind_u`, `wind_v`) to prevent the $359^\circ \to 1^\circ$ wrap-around discontinuity.
  - Short-term rolling averages (`3h`, `6h`) and hourly rate-of-change (`diff()`).

---

## 3. Model Choices & 3-Family Tournament (vs 24h Naive Baseline)
Targets are shifted **24 hours ahead ($T+24$)** using a strict **80/20 chronological split** (reserving the newest 24h strictly for forecasting). Every metric is evaluated independently (**Method 1**) across three model families:
1. **Statistical:** SARIMAX (`statsmodels`)
2. **Classical ML:** Regularized Ridge & Random Forest (`scikit-learn`)
3. **Deep Learning:** PyTorch LSTM (`torch.nn.LSTM`)

### Validation Results (2-Year New York Dataset)
| Metric | Champion Model | Naive Baseline (RMSE) | Champion (RMSE) | Improvement |
| :--- | :--- | :---: | :---: | :---: |
| **Precipitation** | Classical Ridge | 1.211 | **0.854** | **+29.5%** |
| **AQI** | Classical Ridge | 19.422 | **15.565** | **+19.9%** |
| **Humidity** | Classical Random Forest | 16.021 | **13.223** | **+17.5%** |
| **Wind Speed** | Classical Ridge | 1.518 | **1.253** | **+17.5%** |
| **UV Index** | Classical Random Forest | 0.842 | **0.750** | **+10.9%** |
| **Temperature** | Classical Ridge | 2.988 | **2.909** | **+2.6%** |

Models are stored in the Model Registry with a **replacement guard**: a new model replaces the incumbent only if its validation RMSE is strictly better.

---

## 4. Key Issues Encountered & Engineering Fixes
1. **UTC vs PKT Timezone Drift on Cloud Hosts:** Cloud runners (GitHub Actions / Streamlit Cloud) default to UTC. Fixed by introducing `ZoneInfo("Asia/Karachi")` (`get_pkt_now()`) across all dashboard displays, broadcast reports, and ledger logs while keeping Feature Store joins in UTC.
2. **Mixed ISO8601 Timestamp Parsing:** Open-Meteo archive timestamps omit microseconds whereas live Python timestamps include them, causing `pd.to_datetime` failures. Resolved using `format="ISO8601", utc=True`.
3. **Training-Serving Skew:** Mitigated by aligning live ingestion with the same Open-Meteo schema used for 2-year historical training.

---

## 5. Agentic Performance, Drift Detection & Fallbacks
- **LangGraph Architecture (`graph.py`):** Four agents (`Forecast ➔ Alert ➔ Weather Report ➔ Drift`) execute in a single compiled `StateGraph` sharing `AgentWeatherState`.
- **Alert Quality:** Fixed rules evaluate all 6 metrics (AQI, Temperature, Precipitation/Rain Probability, Humidity, UV Index, Wind) for **General Public**, **Sensitive Groups**, and **Outdoor Workers**.
- **LLM Reliability & Failure Logging:** `WeatherReportAgent` and `AlertAgent` invoke Groq (`llama-3.1-8b-instant`) with a deterministic template fallback. Every call's prompt, response, latency, and status are logged to `agent_calls.jsonl`, and any failures are captured in `failure_log.jsonl`.
- **Drift Surveillance:** `DriftAgent` runs Kolmogorov-Smirnov (`ks_2samp`) distribution checks on live 24h features vs historical data and compares recent forecast errors against validation RMSE.
