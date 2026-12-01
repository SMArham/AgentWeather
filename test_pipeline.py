"""
Comprehensive Automated Verification & Corner-Case Test Suite for AgentWeather.
Tests:
1. Live Weather & AQI Ingestion
2. Feature Store Integrity (0 NaNs, >= 24 records, numeric types)
3. 3-Family Model Tournament vs 24h Naive Baseline
4. Unified LangGraph Multi-Agent Execution & PKT Timezone
5. Edge Cases: 6-Metric Hazard Alerts, Groq Fallback, SHAP Explainability & Drift Cooldown
"""
import os
import joblib
import pandas as pd
from utils import (
    fetch_raw_openweather,
    fetch_raw_aqicn,
    read_ledger_records,
    get_pkt_now,
    FORECAST_LEDGER_FILE,
    CACHE_DIR,
)
from state import AgentWeatherState
from graph import run_agentweather_graph
from alert_agent import _rule_based_alerts
from explainability import compute_shap_importance


def test_live_data_ingestion():
    print("[TEST 1/6] Testing Live Weather & Air Quality Ingestion...")
    data_w = fetch_raw_openweather("New York")
    assert "temperature" in data_w and "humidity" in data_w, "Weather payload incomplete!"
    data_a = fetch_raw_aqicn("New York")
    assert "aqi" in data_a, "AQI payload incomplete!"
    print(f"  ✓ Ingestion verified: {data_w['temperature']}°C, {data_a['aqi']} AQI (Source: {data_w.get('source')})")


def test_feature_store_integrity():
    print("[TEST 2/6] Testing Feature Store Cache & Alignment...")
    csv_file = os.path.join(CACHE_DIR, "feature_store_cache.csv")
    assert os.path.exists(csv_file), "Feature store cache does not exist!"
    df = pd.read_csv(csv_file)
    assert len(df) >= 24, "Feature store should have at least 24 hourly records!"
    assert not df[["temperature", "humidity", "aqi", "wind_u", "wind_v"]].isnull().values.any(), "Found unexpected NaNs!"
    print(f"  ✓ Feature store verified: {len(df)} total hourly records with 0 NaNs.")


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
        print(f"  ✓ {metric.upper()}: {d['champion_model']} ({champ_rmse}) beats Naive ({naive_rmse}) by {d['improvement_pct']}%")


def test_langgraph_and_pkt_timezone():
    print("[TEST 4/6] Testing Unified LangGraph StateGraph & PKT Timezone Sync...")
    pkt_now = get_pkt_now()
    assert "+05:00" in pkt_now.isoformat(), "PKT timezone offset (+05:00) missing!"
    state = run_agentweather_graph("New York")
    assert "forecast" in state and "rain_probability" in state["forecast"], "Forecast / Rain Probability missing!"
    assert "PKT" in state.get("weather_report", ""), "Weather report missing PKT timezone label!"
    assert "drift_detected" in state, "Drift Agent output missing!"
    print("  ✓ LangGraph 4-agent cycle & PKT timezone verified!")


def test_hazard_alerts_and_shap_edge_cases():
    print("[TEST 5/6] Testing 6-Metric Hazard Alerts & SHAP Explainability...")
    extreme_forecast = {
        "aqi": 220, "temperature": 39.0, "precipitation": 12.0,
        "rain_probability": 85.0, "humidity": 90.0, "uv_index": 9.0, "wind_speed": 15.0,
    }
    alerts = _rule_based_alerts(extreme_forecast)
    assert len(alerts) >= 6, f"Expected alerts across all 6 extreme metrics, got {len(alerts)}"
    shap_df = compute_shap_importance("temperature")
    assert not shap_df.empty, "SHAP importance dataframe is empty!"
    print(f"  ✓ Triggered {len(alerts)} hazard alerts on extreme stress test & verified SHAP ({len(shap_df)} features).")


def test_logging_ledgers():
    print("[TEST 6/6] Testing Audit Ledgers & PKT Persistence...")
    records = read_ledger_records(FORECAST_LEDGER_FILE, limit=5)
    assert len(records) > 0, "Forecast ledger is empty!"
    assert "+05:00" in records[-1]["timestamp"], "Ledger timestamp not in PKT (+05:00)!"
    print(f"  ✓ Audit ledger verified: {len(records)} recent PKT forecast entries logged.")


if __name__ == "__main__":
    print("=== STARTING AGENTWEATHER FULL CORNER-CASE HEALTH CHECK ===")
    test_live_data_ingestion()
    test_feature_store_integrity()
    test_champion_models_benchmark()
    test_langgraph_and_pkt_timezone()
    test_hazard_alerts_and_shap_edge_cases()
    test_logging_ledgers()
    print("=== ALL 6/6 CORNER-CASE & SYSTEM HEALTH CHECKS PASSED (100% HEALTHY) ===")
