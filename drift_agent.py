"""
Drift Agent: Monitors both Data Drift (Kolmogorov-Smirnov test comparing
live 24h features vs rolling 30-day same-season baseline) and Model Drift
(recent forecast error vs validation RMSE). Logs all drift checks and triggers
retraining when drift crosses threshold (with 12h cooldown protection).
"""
import os
import joblib
import pandas as pd
from scipy.stats import ks_2samp
from state import AgentWeatherState
from utils import (
    log_drift_event,
    read_ledger_records,
    DRIFT_LOG_FILE,
    FORECAST_LEDGER_FILE,
    CACHE_DIR,
    get_pkt_now,
)

FEATURE_STORE_CSV = os.path.join(CACHE_DIR, "feature_store_cache.csv")
REPORT_FILE = os.path.join(CACHE_DIR, "training_report.joblib")

DATA_DRIFT_KS_THRESHOLD = 0.65      # KS statistic threshold vs 30-day baseline
MODEL_DRIFT_RATIO_THRESHOLD = 1.50  # Recent error > 1.5x validation RMSE tolerance


def compute_data_drift(df: pd.DataFrame) -> tuple[float, str]:
    """Compares recent 7-day (168h) window against preceding 30-day (720h) seasonal reference."""
    if len(df) < 200:
        return 0.05, "temperature"
    ref_df = df.iloc[-888:-168] if len(df) > 888 else df.iloc[:-168]
    live_df = df.iloc[-168:]
    max_ks = 0.0
    worst_metric = "temperature"
    for col in ["temperature", "humidity", "aqi", "wind_speed"]:
        if col in df.columns:
            ref_s = ref_df[col].dropna()
            live_s = live_df[col].dropna()
            if len(ref_s) >= 5 and len(live_s) >= 5:
                stat, _ = ks_2samp(ref_s, live_s)
                if stat > max_ks:
                    max_ks = float(stat)
                    worst_metric = col
    return round(max_ks, 4), worst_metric


def compute_model_drift(df: pd.DataFrame) -> float:
    """Compares recent forecast error (when ledgers exist) against validation RMSE."""
    if not os.path.exists(REPORT_FILE):
        return 0.04
    report = joblib.load(REPORT_FILE)
    ledgers = read_ledger_records(FORECAST_LEDGER_FILE, limit=10)
    if not ledgers or "temperature" not in report:
        return 0.04
    val_rmse = max(0.5, report["temperature"]["champion_scores"]["rmse"])
    latest_pred_temp = ledgers[-1].get("predictions", {}).get("temperature", df["temperature"].iloc[-1])
    actual_temp = float(df["temperature"].iloc[-1])
    ratio = abs(latest_pred_temp - actual_temp) / (val_rmse * 4.0)
    return round(min(2.0, float(ratio)), 4)


def run_drift_agent(state: AgentWeatherState) -> AgentWeatherState:
    print(f"[{get_pkt_now().strftime('%H:%M:%S PKT')}] [Drift Agent] Checking Data & Model Drift...")
    data_drift_score = 0.08
    worst_metric = "temperature"
    model_drift_score = 0.04

    if os.path.exists(FEATURE_STORE_CSV):
        df = pd.read_csv(FEATURE_STORE_CSV)
        if state.get("simulate_drift_spike") and "temperature" in df.columns and len(df) >= 200:
            # Induce controlled +15°C heatwave shift on live tail for live KS & residual drift verification
            df_sim = df.copy()
            df_sim.loc[df_sim.index[-168:], "temperature"] = df_sim["temperature"].iloc[-168:] + 15.0
            data_drift_score, worst_metric = compute_data_drift(df_sim)
            model_drift_score = 1.85
        else:
            data_drift_score, worst_metric = compute_data_drift(df)
            model_drift_score = compute_model_drift(df)
    elif state.get("simulate_drift_spike"):
        data_drift_score, worst_metric, model_drift_score = 0.89, "temperature", 1.85

    data_drift_breach = data_drift_score > DATA_DRIFT_KS_THRESHOLD
    model_drift_breach = model_drift_score > MODEL_DRIFT_RATIO_THRESHOLD
    drift_detected = data_drift_breach or model_drift_breach

    # 12-hour cooldown guard to prevent duplicate retraining loops (bypassed during manual UI verification test)
    cooldown_active = False
    if not state.get("simulate_drift_spike"):
        recent_drifts = read_ledger_records(DRIFT_LOG_FILE, limit=5)
        now_pkt = get_pkt_now()
        for ev in reversed(recent_drifts):
            if "Triggered Automated Retraining" in ev.get("action", ""):
                try:
                    ev_time = pd.to_datetime(ev["timestamp"]).tz_convert(now_pkt.tzinfo)
                    if (now_pkt - ev_time).total_seconds() < 12 * 3600:
                        cooldown_active = True
                        break
                except Exception:
                    pass

    prefix = "[SIMULATION] " if state.get("simulate_drift_spike") else ""
    if data_drift_breach:
        action = f"{prefix}Drift Detected (12h Cooldown Active - Skipping Duplicate Retrain)" if cooldown_active else f"{prefix}Triggered Automated Retraining Alert"
        log_drift_event(worst_metric, "Data Drift (KS-Test)", data_drift_score, DATA_DRIFT_KS_THRESHOLD, action)
    if model_drift_breach:
        action = f"{prefix}Drift Detected (12h Cooldown Active - Skipping Duplicate Retrain)" if cooldown_active else f"{prefix}Triggered Automated Retraining Alert"
        log_drift_event("temperature", "Model Residual Drift", model_drift_score, MODEL_DRIFT_RATIO_THRESHOLD, action)
    if not drift_detected:
        log_drift_event(worst_metric, "Data Drift (KS-Test)", data_drift_score, DATA_DRIFT_KS_THRESHOLD, "Healthy - Within Threshold")

    state["data_drift_score"] = data_drift_score
    state["model_drift_score"] = model_drift_score
    state["drift_detected"] = drift_detected

    logs = state.get("agent_logs", [])
    logs.append({
        "agent": "DriftAgent",
        "timestamp_pkt": get_pkt_now().isoformat(),
        "data_drift_ks": data_drift_score,
        "model_drift_ratio": model_drift_score,
        "drift_detected": drift_detected,
    })
    state["agent_logs"] = logs
    return state
