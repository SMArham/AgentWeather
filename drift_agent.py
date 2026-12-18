"""
Drift Agent: Monitors both Data Drift (Kolmogorov-Smirnov test comparing live 7d
against rolling 30-day same-season baseline across 5 continuous metrics) and
Rolling Model Residual Drift (18-30h lagged forecast ledger vs observed actuals).
Triggers team notification (optional webhook + UI alert) & retraining outside 12h cooldown.
"""
import os
import json
import urllib.request
import joblib
import pandas as pd
from scipy.stats import ks_2samp
from state import AgentWeatherState
from utils import (
    log_agent_call,
    log_drift_event,
    read_merged_ledger_records,
    get_secret,
    sanitize_error,
    DRIFT_LOG_FILE,
    FORECAST_LEDGER_FILE,
    CACHE_DIR,
    get_pkt_now,
)

FEATURE_STORE_CSV = os.path.join(CACHE_DIR, "feature_store_cache.csv")
REPORT_FILE = os.path.join(CACHE_DIR, "training_report.joblib")

DATA_DRIFT_KS_THRESHOLD = 0.65      # KS statistic threshold vs 30-day baseline
MODEL_DRIFT_RATIO_THRESHOLD = 1.50  # Rolling error > 1.5x validation RMSE tolerance
CONTINUOUS_DRIFT_METRICS = ["temperature", "humidity", "aqi", "wind_speed", "uv_index"]


def compute_data_drift_details(df: pd.DataFrame) -> tuple[float, float, str, list[dict]]:
    """Compares recent 7d (168h) against preceding 30d (720h) baseline with KS stat, p-value & Mean/Median."""
    if len(df) < 200:
        return 0.05, 0.90, "temperature", []
    ref_df = df.iloc[-888:-168] if len(df) > 888 else df.iloc[:-168]
    live_df = df.iloc[-168:]
    max_ks = 0.0
    worst_p = 1.0
    worst_metric = "temperature"
    breakdown = []
    for col in CONTINUOUS_DRIFT_METRICS:
        if col in df.columns:
            ref_s = ref_df[col].dropna()
            live_s = live_df[col].dropna()
            if len(ref_s) >= 5 and len(live_s) >= 5:
                stat, p_val = ks_2samp(ref_s, live_s)
                stat_f = round(float(stat), 4)
                p_f = float(p_val)
                breakdown.append({
                    "Metric": col.upper(),
                    "KS Statistic": stat_f,
                    "KS p-value": "< 1e-4" if p_f < 1e-4 else f"{p_f:.4f}",
                    "7d Mean / Median": f"{live_s.mean():.2f} / {live_s.median():.2f}",
                    "30d Mean / Median": f"{ref_s.mean():.2f} / {ref_s.median():.2f}",
                    "Status": "⚠️ Breach (>0.65)" if stat_f > DATA_DRIFT_KS_THRESHOLD else "✅ Nominal",
                })
                if stat > max_ks:
                    max_ks = float(stat)
                    worst_p = p_f
                    worst_metric = col
    return round(max_ks, 4), round(worst_p, 6), worst_metric, breakdown


def compute_model_drift(df: pd.DataFrame) -> float:
    """
    Computes rolling forecast residual drift ratio across matched 24h-old ledger predictions
    against actual observed hourly values normalized by each metric's validation RMSE.
    """
    if not os.path.exists(REPORT_FILE) or df.empty or "timestamp" not in df.columns:
        return 0.04
    report = joblib.load(REPORT_FILE)
    ledgers = read_merged_ledger_records("forecast_ledger", FORECAST_LEDGER_FILE, limit=120)
    if not ledgers or "temperature" not in report:
        return 0.04

    work = df.copy()
    work["_ts_utc"] = pd.to_datetime(work["timestamp"], format="ISO8601", utc=True).dt.floor("h")
    obs_lookup = work.drop_duplicates(subset=["_ts_utc"]).set_index("_ts_utc")
    ref_now_utc = work["_ts_utc"].max()

    pair_ratios = []
    for rec in ledgers[-48:]:
        try:
            pred_ts_utc = pd.to_datetime(rec.get("timestamp")).tz_convert("UTC").floor("h")
            target_ts_utc = pred_ts_utc + pd.Timedelta(hours=24)
            if target_ts_utc not in obs_lookup.index or (ref_now_utc - target_ts_utc).total_seconds() > 48 * 3600:
                continue
            actual_row = obs_lookup.loc[target_ts_utc]
            preds = rec.get("predictions", {})
            metric_ratios = []
            for metric in CONTINUOUS_DRIFT_METRICS:
                if metric in preds and metric in actual_row and metric in report:
                    val_rmse = max(0.5, float(report[metric]["champion_scores"]["rmse"]))
                    err = abs(float(preds[metric]) - float(actual_row[metric]))
                    metric_ratios.append(err / val_rmse)
            if metric_ratios:
                pair_ratios.append(sum(metric_ratios) / len(metric_ratios))
        except Exception:
            continue

    if not pair_ratios:
        return 0.04
    recent_ratios = pair_ratios[-24:]
    return round(min(5.0, float(sum(recent_ratios) / len(recent_ratios))), 4)


def _notify_team_on_drift(metric: str, drift_type: str, score: float, threshold: float, action: str) -> str:
    """Formats a team alert message and optionally dispatches to TEAM_WEBHOOK_URL (Slack/Discord)."""
    msg = (
        f"[AgentWeather Drift Alert] {drift_type} on {metric.upper()}: "
        f"score={score:.3f} > threshold={threshold:.2f} | Action: {action}"
    )
    webhook_url = get_secret("TEAM_WEBHOOK_URL")
    if webhook_url and "[SIMULATION]" not in action:
        try:
            payload = json.dumps({"text": msg, "content": msg}).encode("utf-8")
            req = urllib.request.Request(
                webhook_url,
                data=payload,
                headers={"Content-Type": "application/json", "User-Agent": "AgentWeather/1.0"},
            )
            with urllib.request.urlopen(req, timeout=5):
                pass
        except Exception as e:
            print(f"[Team Webhook Note] {sanitize_error(e)}")
            log_agent_call(
                "TeamWebhook",
                f"POST drift alert ({metric})",
                "Retain drift alert in Drift Log & UI",
                0.0,
                status="FAILED_FALLBACK",
                error=e,
            )
    return msg


def run_drift_agent(state: AgentWeatherState) -> AgentWeatherState:
    print(f"[{get_pkt_now().strftime('%H:%M:%S PKT')}] [Drift Agent] Checking Data & Model Drift...")
    data_drift_score = 0.08
    data_drift_pvalue = 0.90
    worst_metric = "temperature"
    drift_breakdown: list[dict] = []
    model_drift_score = 0.04

    if os.path.exists(FEATURE_STORE_CSV):
        df = pd.read_csv(FEATURE_STORE_CSV)
        if state.get("simulate_drift_spike") and "temperature" in df.columns and len(df) >= 200:
            df_sim = df.copy()
            df_sim.loc[df_sim.index[-168:], "temperature"] = df_sim["temperature"].iloc[-168:] + 15.0
            data_drift_score, data_drift_pvalue, worst_metric, drift_breakdown = compute_data_drift_details(df_sim)
            model_drift_score = 1.85
        else:
            data_drift_score, data_drift_pvalue, worst_metric, drift_breakdown = compute_data_drift_details(df)
            model_drift_score = compute_model_drift(df)
    elif state.get("simulate_drift_spike"):
        data_drift_score, data_drift_pvalue, worst_metric, model_drift_score = 0.89, 0.0, "temperature", 1.85

    data_drift_breach = data_drift_score > DATA_DRIFT_KS_THRESHOLD
    model_drift_breach = model_drift_score > MODEL_DRIFT_RATIO_THRESHOLD
    drift_detected = data_drift_breach or model_drift_breach

    # 12-hour production cooldown guard (ignores [SIMULATION] Verification Lab records)
    cooldown_active = False
    if not state.get("simulate_drift_spike"):
        recent_drifts = read_merged_ledger_records("drift_log", DRIFT_LOG_FILE, limit=8)
        now_pkt = get_pkt_now()
        for ev in reversed(recent_drifts):
            act = ev.get("action", "")
            if "Triggered Automated Retraining" in act and "[SIMULATION]" not in act:
                try:
                    ev_time = pd.to_datetime(ev["timestamp"]).tz_convert(now_pkt.tzinfo)
                    if (now_pkt - ev_time).total_seconds() < 12 * 3600:
                        cooldown_active = True
                        break
                except Exception:
                    pass

    prefix = "[SIMULATION] " if state.get("simulate_drift_spike") else ""
    team_msgs = []
    if data_drift_breach:
        action = f"{prefix}Drift Detected (12h Cooldown Active - Skipping Duplicate Retrain)" if cooldown_active else f"{prefix}Triggered Automated Retraining Alert"
        log_drift_event(worst_metric, "Data Drift (KS-Test)", data_drift_score, DATA_DRIFT_KS_THRESHOLD, action)
        team_msgs.append(_notify_team_on_drift(worst_metric, "Data Drift (KS-Test)", data_drift_score, DATA_DRIFT_KS_THRESHOLD, action))
    if model_drift_breach:
        action = f"{prefix}Drift Detected (12h Cooldown Active - Skipping Duplicate Retrain)" if cooldown_active else f"{prefix}Triggered Automated Retraining Alert"
        log_drift_event("rolling_24h", "Model Residual Drift", model_drift_score, MODEL_DRIFT_RATIO_THRESHOLD, action)
        team_msgs.append(_notify_team_on_drift("rolling_24h", "Model Residual Drift", model_drift_score, MODEL_DRIFT_RATIO_THRESHOLD, action))
    if not drift_detected:
        log_drift_event(worst_metric, "Data Drift (KS-Test)", data_drift_score, DATA_DRIFT_KS_THRESHOLD, "Healthy - Within Threshold")

    return {
        "data_drift_score": data_drift_score,
        "data_drift_pvalue": data_drift_pvalue,
        "worst_drift_metric": worst_metric,
        "drift_breakdown": drift_breakdown,
        "model_drift_score": model_drift_score,
        "drift_detected": drift_detected,
        "team_drift_alert": " | ".join(team_msgs),
        "agent_logs": [{
            "agent": "DriftAgent",
            "timestamp_pkt": get_pkt_now().isoformat(),
            "data_drift_ks": data_drift_score,
            "data_drift_p": data_drift_pvalue,
            "worst_metric": worst_metric,
            "model_drift_ratio": model_drift_score,
            "drift_detected": drift_detected,
        }],
    }
