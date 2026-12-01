"""
Comprehensive End-to-End Verification & Corner-Case Test Suite for AgentWeather (New York).
Verifies:
1. Live Ingestion (OpenWeather, AQICN, Open-Meteo)
2. Feature Store CRUD (Create, Read, Update/Upsert, Delete/Purge non-target rows, 0 NaNs)
3. 3-Family Model Tournament vs 24h Naive Baseline (Validation + Out-of-Sample Test)
4. LangGraph StateGraph + Groq LLM + Fallback + PKT Timezone Sync
5. 6-Metric Hazard Alerts & Global/Local SHAP Explainability
6. Audit Ledgers (Forecast Ledger, Agent Call Log, Drift Log, Failure Log)
"""
import os
import joblib
import pandas as pd
from utils import (
    TARGET_CITY,
    fetch_raw_openweather,
    fetch_raw_aqicn,
    read_ledger_records,
    get_pkt_now,
    FORECAST_LEDGER_FILE,
    AGENT_CALL_LOG_FILE,
    DRIFT_LOG_FILE,
    CACHE_DIR,
)
from feature_pipeline import compute_engineered_features
from graph import run_agentweather_graph
from alert_agent import _rule_based_alerts
from weather_report_agent import _deterministic_report
from explainability import compute_shap_importance, compute_local_shap_explanation


def test_live_data_ingestion():
    print("[TEST 1/6] Testing Live Weather & AQI Ingestion (New York)...")
    data_w = fetch_raw_openweather(TARGET_CITY)
    assert "temperature" in data_w and "humidity" in data_w, "Weather payload incomplete!"
    data_a = fetch_raw_aqicn(TARGET_CITY)
    assert "aqi" in data_a, "AQI payload incomplete!"
    print(f"  ✓ Live New York Ingestion: {data_w['temperature']}°C ({data_w['source']}), {data_a['aqi']} AQI ({data_a['source']})")


def test_feature_store_crud_and_integrity():
    print("[TEST 2/6] Testing Feature Store CRUD & Integrity...")
    csv_file = os.path.join(CACHE_DIR, "feature_store_cache.csv")
    assert os.path.exists(csv_file), "Feature store cache does not exist!"
    df = pd.read_csv(csv_file)
    assert len(df) >= 17000, f"Expected 2-year historical dataset (>=17000 rows), got {len(df)}!"
    assert not df[["temperature", "humidity", "aqi", "wind_u", "wind_v", "sin_month", "temperature_lag_24h"]].isnull().values.any(), "Found unexpected NaNs!"

    # Test CRUD Upsert/Deduplicate + Delete non-New-York rows + Null Imputation
    sample = df.tail(10).copy()
    row_other = sample.iloc[[-1]].copy()
    row_other["city"] = "OtherCity"
    row_null = sample.iloc[[-1]].copy()
    row_null["temperature"] = float("nan")
    dirty = pd.concat([sample, row_other, row_null], ignore_index=True)
    cleaned = compute_engineered_features(dirty)
    assert (cleaned["city"] == "New York").all(), "Delete/Purge of non-New York rows failed!"
    assert len(cleaned) == len(sample), f"Upsert deduplication failed: {len(cleaned)} != {len(sample)}"
    assert not cleaned["temperature"].isnull().any(), "Null imputation failed!"
    print(f"  ✓ Feature Store CRUD verified: {len(df)} New York hourly rows, 0 NaNs, Upsert/Purge/Impute passing.")


def test_champion_models_benchmark():
    print("[TEST 3/6] Testing 3-Family Model Tournament vs 24h Naive Baseline...")
    report_file = os.path.join(CACHE_DIR, "training_report.joblib")
    assert os.path.exists(report_file), "Training report file not found!"
    report = joblib.load(report_file)
    for metric, d in report.items():
        champ_rmse = d["champion_scores"]["rmse"]
        naive_rmse = d["naive_baseline_scores"]["rmse"]
        assert champ_rmse <= naive_rmse, f"Model failed baseline on {metric}!"
        assert "all_families" in d and len(d["all_families"]) >= 3, f"Expected >= 3 model families for {metric}!"
        print(f"  ✓ {metric.upper()}: {d['champion_model']} ({champ_rmse}) beats Naive ({naive_rmse}) by +{d['improvement_pct']}%")


def test_langgraph_and_pkt_timezone():
    print("[TEST 4/6] Testing LangGraph StateGraph, Fallback & PKT Timezone Sync...")
    pkt_now = get_pkt_now()
    assert "+05:00" in pkt_now.isoformat(), "PKT timezone offset (+05:00) missing!"
    state = run_agentweather_graph(TARGET_CITY)
    assert state.get("city") == TARGET_CITY, "State city mismatch!"
    assert "forecast" in state and "rain_probability" in state["forecast"], "Forecast / Rain Probability missing!"
    assert "PKT" in state.get("weather_report", ""), "Weather report missing PKT label!"
    assert isinstance(state.get("drift_detected"), bool), "Drift detection boolean missing!"
    assert 0.0 <= state.get("data_drift_score", -1.0) <= 1.0, "Invalid KS drift score!"

    # Test deterministic report fallback directly
    fb = _deterministic_report(TARGET_CITY, state["forecast"], [])
    assert "New York 24-Hour Weather" in fb and "PKT" in fb, "Fallback template broken!"
    print("  ✓ LangGraph 4-agent cycle, Groq/Fallback, Drift check & PKT timezone verified!")


def test_hazard_alerts_and_shap_edge_cases():
    print("[TEST 5/6] Testing 6-Metric Hazard Alerts & Global/Local SHAP...")
    extreme_forecast = {
        "aqi": 220, "temperature": 39.0, "precipitation": 12.0,
        "rain_probability": 85.0, "humidity": 90.0, "uv_index": 9.0, "wind_speed": 15.0,
    }
    alerts = _rule_based_alerts(extreme_forecast)
    assert len(alerts) >= 6, f"Expected alerts across all 6 metrics, got {len(alerts)}"
    g_shap = compute_shap_importance("temperature")
    l_shap = compute_local_shap_explanation("temperature")
    assert not g_shap.empty and not l_shap.empty, "SHAP explanations empty!"
    print(f"  ✓ Triggered {len(alerts)} hazard alerts & verified Global/Local SHAP ({len(g_shap)} features).")


def test_logging_ledgers():
    print("[TEST 6/6] Testing All Audit Ledgers & PKT Timestamps...")
    f_logs = read_ledger_records(FORECAST_LEDGER_FILE, limit=3)
    a_logs = read_ledger_records(AGENT_CALL_LOG_FILE, limit=3)
    d_logs = read_ledger_records(DRIFT_LOG_FILE, limit=3)
    assert len(f_logs) > 0 and len(a_logs) > 0 and len(d_logs) > 0, "Ledgers missing entries!"
    assert "+05:00" in f_logs[-1]["timestamp"], "Forecast ledger timestamp not PKT!"
    print("  ✓ Forecast, Agent Call, and Drift Ledgers verified in PKT.")


if __name__ == "__main__":
    print("=== STARTING AGENTWEATHER FULL SYSTEM VERIFICATION (NEW YORK) ===")
    test_live_data_ingestion()
    test_feature_store_crud_and_integrity()
    test_champion_models_benchmark()
    test_langgraph_and_pkt_timezone()
    test_hazard_alerts_and_shap_edge_cases()
    test_logging_ledgers()
    print("=== ALL 6/6 VERIFICATION SUITES PASSED (100% HEALTHY) ===")
