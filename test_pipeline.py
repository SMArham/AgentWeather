"""
Comprehensive End-to-End Verification & Corner-Case Test Suite for AgentWeather (New York).
Verifies:
1. Live Ingestion (OpenWeather, AQICN, Open-Meteo)
2. Feature Store CRUD (Create, Read, Update/Upsert, Delete/Purge non-target rows, 0 NaNs)
3. 4-Family Model Tournament vs 24h Naive Baseline (Validation + Out-of-Sample Test)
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
    SOURCE_PROVENANCE_FILE,
    CACHE_DIR,
)
from feature_pipeline import (
    align_and_validate_hourly,
    apply_tiered_imputation,
    compute_engineered_features,
    validate_imputation_quality,
)
from graph import run_agentweather_graph
from alert_agent import _rule_based_alerts
from weather_report_agent import _deterministic_report
from copilot_agent import ask_agentweather_copilot, get_seasonal_summary_tool
from explainability import compute_shap_importance, compute_local_shap_explanation, compute_shap_full_bundle
from eda import compute_summary_statistics, compute_correlation_matrix, compute_variance_tests, compute_monthly_seasonality


def test_live_data_ingestion():
    print("[TEST 1/6] Testing Live Weather & AQI Ingestion + Staleness/Outage Guards (New York)...")
    data_w = fetch_raw_openweather(TARGET_CITY, sync_cloud=False)
    assert "temperature" in data_w and "humidity" in data_w, "Weather payload incomplete!"
    data_a = fetch_raw_aqicn(TARGET_CITY, sync_cloud=False)
    assert "aqi" in data_a, "AQI payload incomplete!"

    # Isolated API scenario checks: Fresh AQICN vs Stale >3h AQICN vs '-' Glitch vs Stale OpenWeather
    import tempfile
    import requests
    from datetime import datetime, timedelta, timezone
    from unittest.mock import MagicMock, patch
    import utils as _u

    now_utc = datetime.now(timezone.utc)
    fresh_iso = (now_utc - timedelta(minutes=75)).isoformat()
    stale_iso = (now_utc - timedelta(hours=6)).isoformat()
    stale_dt = int((now_utc - timedelta(hours=5)).timestamp())

    def _mock_resp(code, body):
        m = MagicMock()
        m.status_code = code
        m.json.return_value = body
        return m

    om_stub = {
        "source": "Open-Meteo_Live", "temperature": 4.2, "humidity": 72.0,
        "wind_speed": 3.1, "wind_deg": 250.0, "precipitation": 0.0,
        "uv_index": 1.2, "aqi": 64.0, "timestamp": now_utc.isoformat(),
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_fail = os.path.join(tmpdir, "failure.jsonl")
        tmp_calls = os.path.join(tmpdir, "calls.jsonl")
        with (
            patch.object(_u, "FAILURE_LOG_FILE", tmp_fail),
            patch.object(_u, "AGENT_CALL_LOG_FILE", tmp_calls),
            patch.object(_u, "fetch_open_meteo_live", return_value=dict(om_stub)),
        ):
            # A. Fresh AQICN (<3h) accepted as AQICN_Live with age_minutes
            with patch("requests.get", return_value=_mock_resp(200, {
                "status": "ok",
                "data": {"aqi": 58, "time": {"iso": fresh_iso}, "city": {"name": "New York"}},
            })):
                ok_res = fetch_raw_aqicn(TARGET_CITY, api_token="test_tok", sync_cloud=False)
                assert ok_res["source"] == "AQICN_Live" and ok_res["aqi"] == 58.0 and ok_res.get("age_minutes", 999) < 120.0

            # B. Stale AQICN (>3h) rejected -> Open-Meteo backup + failure_log recorded
            with patch("requests.get", return_value=_mock_resp(200, {
                "status": "ok",
                "data": {"aqi": 58, "time": {"iso": stale_iso}, "city": {"name": "New York"}},
            })):
                stale_res = fetch_raw_aqicn(TARGET_CITY, api_token="test_tok", sync_cloud=False)
                assert stale_res["source"] == "Open-Meteo_Live" and "Stale AQICN" in stale_res.get("fallback_reason", "")

            # C. AQICN '-' offline glitch rejected cleanly -> Open-Meteo backup
            with patch("requests.get", return_value=_mock_resp(200, {
                "status": "ok",
                "data": {"aqi": "-", "time": {"iso": fresh_iso}},
            })):
                dash_res = fetch_raw_aqicn(TARGET_CITY, api_token="test_tok", sync_cloud=False)
                assert dash_res["source"] == "Open-Meteo_Live" and "unavailable" in dash_res.get("fallback_reason", "").lower()

            # D. Stale OpenWeather dt (>3h) rejected -> Open-Meteo backup + failure_log recorded
            with patch("requests.get", return_value=_mock_resp(200, {
                "dt": stale_dt, "main": {"temp": 10.0, "humidity": 60.0}, "wind": {"speed": 3.0},
            })):
                ow_stale = fetch_raw_openweather(TARGET_CITY, api_key="test_ow", sync_cloud=False)
                assert ow_stale["source"] == "Open-Meteo_Live" and "Stale OpenWeather" in ow_stale.get("fallback_reason", "")

            logged_failures = read_ledger_records(tmp_fail, limit=10)
            comps = {r["agent"] for r in logged_failures}
            assert "AQICNAPI" in comps and "OpenWeatherAPI" in comps, f"Missing API failures in failure_log: {logged_failures}"
            assert all(r["status"] == "FAILED_FALLBACK" for r in logged_failures), "Expected FAILED_FALLBACK status!"

    print(f"  ✓ Live Ingestion ({data_w['temperature']}°C {data_w['source']}, {data_a['aqi']} {data_a['source']}) + Stale/Error Fallback Guards verified.")


def test_feature_store_crud_and_integrity():
    print("[TEST 2/6] Testing Feature Store CRUD & Integrity...")
    csv_file = os.path.join(CACHE_DIR, "feature_store_cache.csv")
    assert os.path.exists(csv_file), "Feature store cache does not exist!"
    df = pd.read_csv(csv_file)
    assert len(df) >= 17000, f"Expected 2-year historical dataset (>=17000 rows), got {len(df)}!"
    assert "is_imputed" in df.columns, "Missing `is_imputed` flag column!"
    ts_parsed = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
    assert (ts_parsed == ts_parsed.dt.floor("h")).all(), "Found non-rounded sub-hourly timestamps!"
    assert not ts_parsed.duplicated().any(), "Found duplicate hourly timestamps!"
    assert not df[["temperature", "humidity", "aqi", "wind_u", "wind_v", "sin_month", "temperature_lag_24h"]].isnull().values.any(), "Found unexpected NaNs!"

    # Test CRUD Upsert/Average same-hour + Delete non-New-York rows + Out-of-Range & Null Imputation
    sample = df.tail(10).copy()
    row_other = sample.iloc[[-1]].copy()
    row_other["city"] = "OtherCity"
    row_null = sample.iloc[[-1]].copy()
    row_null["temperature"] = float("nan")
    row_subhour = sample.iloc[[-1]].copy()
    row_subhour["timestamp"] = (pd.to_datetime(row_subhour["timestamp"].iloc[0], utc=True) + pd.Timedelta(minutes=25)).isoformat()
    row_subhour["temperature"] = float(sample["temperature"].iloc[-1]) + 2.0
    dirty = pd.concat([sample, row_other, row_null, row_subhour], ignore_index=True)
    cleaned = compute_engineered_features(dirty)
    assert (cleaned["city"] == "New York").all(), "Delete/Purge of non-New York rows failed!"
    assert len(cleaned) == len(sample), f"Hourly alignment/averaging failed: {len(cleaned)} != {len(sample)}"
    assert abs(float(cleaned["temperature"].iloc[-1]) - (float(sample["temperature"].iloc[-1]) + 1.0)) < 1e-4, "Same-hour averaging failed!"
    assert not cleaned["temperature"].isnull().any(), "Null imputation failed!"

    # Verify out-of-range detection nullifies invalid sensor & domain-physics values before imputation
    bad_range = sample.copy()
    bad_range.loc[bad_range.index[3], "humidity"] = 250.0  # > 100% invalid
    bad_range.loc[bad_range.index[4], "aqi"] = 0.0  # dead-sensor glitch (AQI <= 0)
    aligned_bad, stats_bad = align_and_validate_hourly(bad_range)
    assert stats_bad["out_of_range_nullified"] >= 2, "Out-of-range check did not catch invalid humidity/aqi!"
    assert pd.isna(aligned_bad.loc[3, "humidity"]) and pd.isna(aligned_bad.loc[4, "aqi"]), "Invalid sensor value was not nullified prior to imputation!"

    ny_hours = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True).dt.tz_convert("America/New_York").dt.hour
    night_rows = df[ny_hours.isin([1, 2, 3, 23])].tail(3).copy()
    if not night_rows.empty:
        night_rows.loc[night_rows.index[0], "uv_index"] = 4.5
        aligned_night, stats_night = align_and_validate_hourly(night_rows)
        assert stats_night["out_of_range_nullified"] >= 1 and pd.isna(aligned_night.loc[0, "uv_index"]), "NY nighttime UV > 1.0 glitch was not nullified!"
    print(f"  ✓ Feature Store CRUD & Hourly Alignment verified: {len(df)} New York hourly rows, 0 NaNs, 0 duplicates.")


def test_champion_models_benchmark():
    print("[TEST 3/6] Testing 4-Family Model Tournament vs 24h Naive Baseline...")
    report_file = os.path.join(CACHE_DIR, "training_report.joblib")
    assert os.path.exists(report_file), "Training report file not found!"
    anchor_file = os.path.join(CACHE_DIR, "models", "horizon_anchors.joblib")
    assert os.path.exists(anchor_file), "Multi-horizon anchor bundle not found!"
    anchors = joblib.load(anchor_file)
    assert all(len(anchors.get(m, {})) == 5 for m in ("temperature", "humidity", "aqi", "uv_index", "wind_speed", "precipitation")), "Missing +1h/+3h/+6h/+12h/+18h anchors!"
    assert all(anchors["temperature"][h].get("val_rmse") is not None and anchors["temperature"][h].get("test_rmse") is not None for h in (1, 3, 6, 12, 18)), "Missing calibrated horizon RMSE benchmarks!"
    report = joblib.load(report_file)
    for metric, d in report.items():
        champ_rmse = d["champion_scores"]["rmse"]
        naive_rmse = d["naive_baseline_scores"]["rmse"]
        assert champ_rmse <= naive_rmse, f"Model failed baseline on {metric}!"
        assert "all_families" in d and len(d["all_families"]) >= 6, f"Expected >= 6 model candidates across 4 families for {metric}!"
        assert "test_p_value" in d and "cal_68_pct" in d and "cal_95_pct" in d, f"Missing statistical significance or PI calibration for {metric}!"
        assert "overfit_ratio" in d and "ts_cv_rmse" in d and "adj_r2" in d.get("test_scores", {}), f"Missing FitRatio/TS-CV/Adj-R² diagnostics for {metric}!"
        print(f"  ✓ {metric.upper()}: {d['champion_model']} ({champ_rmse}) beats Naive ({naive_rmse}) by +{d['improvement_pct']}% | p={d['test_p_value']} | FitRatio={d['overfit_ratio']}x | TS-CV={d['ts_cv_rmse']} | PI68/95={d['cal_68_pct']}%/{d['cal_95_pct']}%")


def test_langgraph_and_pkt_timezone():
    print("[TEST 4/6] Testing LangGraph StateGraph, Fallback & PKT Timezone Sync...")
    pkt_now = get_pkt_now()
    assert "+05:00" in pkt_now.isoformat(), "PKT timezone offset (+05:00) missing!"
    state = run_agentweather_graph(TARGET_CITY)
    assert state.get("city") == TARGET_CITY, "State city mismatch!"
    assert "forecast" in state and "rain_probability" in state["forecast"], "Forecast / Rain Probability missing!"
    traj = state.get("forecast_trajectory", [])
    assert len(traj) == 24 and "temp_upper" in traj[0] and "ny_local_time" in traj[0], "Trajectory uncertainty/NY-local missing!"
    # Verify NY daytime UV > 0 and NY nighttime UV == 0 (no 10-hour PKT solar phase inversion)
    ny_day_uvs = [r["uv_index"] for r in traj if 10 <= int(r["ny_local_time"][:2]) <= 14]
    ny_night_uvs = [r["uv_index"] for r in traj if int(r["ny_local_time"][:2]) in (0, 1, 2, 3, 22, 23)]
    assert (not ny_day_uvs or max(ny_day_uvs) > 0.0) and all(u == 0.0 for u in ny_night_uvs), f"NY solar cycle inverted: day={ny_day_uvs}, night={ny_night_uvs}"

    # Verify offline stale-cache lag alignment (00:00 EST row served 8h later at 08:00 EST still peaks at noon)
    from datetime import timedelta
    from unittest.mock import patch
    from zoneinfo import ZoneInfo
    import forecast_agent as _fa
    df_cache = pd.read_csv(os.path.join(CACHE_DIR, "feature_store_cache.csv")).tail(24)
    ny_h = pd.to_datetime(df_cache["timestamp"], format="ISO8601", utc=True).dt.tz_convert(ZoneInfo("America/New_York")).dt.hour
    midnight_rows = df_cache[ny_h == 0]
    if not midnight_rows.empty:
        mid_row = midnight_rows.iloc[-1]
        ap_m, ar_m = _fa._compute_anchor_predictions(mid_row)
        lagged_now = (pd.to_datetime(mid_row["timestamp"], format="ISO8601", utc=True) + timedelta(hours=8)).astimezone(ZoneInfo("Asia/Karachi"))
        with patch.object(_fa, "get_pkt_now", return_value=lagged_now):
            lag_traj = _fa.generate_24h_trajectory(mid_row, {"temperature": float(mid_row["temperature"]), "humidity": float(mid_row["humidity"]), "aqi": float(mid_row["aqi"]), "uv_index": 0.0, "wind_speed": float(mid_row["wind_speed"]), "precipitation": 0.0}, {"temperature": 3.2, "aqi": 18.0}, ap_m, ar_m).to_dict(orient="records")
        lag_day_uvs = [r["uv_index"] for r in lag_traj if 10 <= int(r["ny_local_time"][:2]) <= 14]
        assert lag_day_uvs and max(lag_day_uvs) > 0.0, f"Stale-cache UV lag inversion: {lag_day_uvs}"
    assert "PKT" in state.get("weather_report", ""), "Weather report missing PKT label!"
    assert int(state.get("report_quality_score", 0)) >= 80, f"Low compliance critic score: {state.get('report_quality_score')}"
    assert "km/h" not in state.get("weather_report", "").lower() and "m/s" in state.get("weather_report", "").lower(), "Wind units mismatch in report!"
    assert isinstance(state.get("drift_detected"), bool), "Drift detection boolean missing!"
    assert 0.0 <= state.get("data_drift_score", -1.0) <= 1.0, "Invalid KS drift score!"
    assert "data_drift_pvalue" in state and len(state.get("drift_breakdown", [])) == 5, "Missing 5-metric KS p-value/median breakdown!"
    assert state.get("schema_verified") is True and int(state.get("feature_count", 0)) >= 20, "Training-serving schema parity failed!"
    assert "Multi-Horizon ML" in state.get("serving_source", ""), f"Multi-horizon ML trajectory not active: {state.get('serving_source')}"
    trace_agents = [entry.get("agent") for entry in state.get("agent_logs", [])]
    assert set(trace_agents) == {"ForecastAgent", "AlertAgent", "WeatherReportAgent", "DriftAgent"} and len(trace_agents) == 4, f"Parallel reducer log mismatch: {trace_agents}"

    # Test conditional routing in hourly-schedule mode when no alerts exist
    hourly_state = run_agentweather_graph(TARGET_CITY, force_report=False)
    assert hourly_state.get("weather_report") and len(hourly_state["weather_report"]) >= 120, "Conditional route returned missing/truncated report!"

    # Test deterministic report fallback directly
    fb = _deterministic_report(TARGET_CITY, state["forecast"], [])
    assert "New York 24-Hour Weather" in fb and "PKT" in fb, "Fallback template broken!"
    print("  ✓ LangGraph conditional routing, NY solar physics, +/-RMSE bands & PKT timezone verified!")


def test_hazard_alerts_and_shap_edge_cases():
    print("[TEST 5/6] Testing 6-Metric Hazard Alerts & Global/Local SHAP...")
    extreme_forecast = {
        "aqi": 220, "temperature": 39.0, "precipitation": 12.0,
        "rain_probability": 85.0, "humidity": 90.0, "uv_index": 9.0, "wind_speed": 15.0,
    }
    alerts = _rule_based_alerts(extreme_forecast, attach_shap=True)
    assert len(alerts) >= 6, f"Expected alerts across all 6 metrics, got {len(alerts)}"
    assert any(a.get("drivers") for a in alerts), "SHAP drivers missing from hazard alerts!"
    for shap_metric in ("temperature", "wind_speed", "uv_index", "precipitation", "aqi"):
        g_shap = compute_shap_importance(shap_metric)
        l_shap = compute_local_shap_explanation(shap_metric)
        bundle = compute_shap_full_bundle(shap_metric, sample_size=30)
        assert not g_shap.empty and not l_shap.empty, f"SHAP explanations empty for {shap_metric}!"
        assert bundle and not bundle["beeswarm_df"].empty and not bundle["dependence_df"].empty, f"SHAP Waterfall/Beeswarm empty for {shap_metric}!"
        wf = bundle["waterfall"]
        assert abs((wf["base_value"] + wf["sum_contributions"]) - wf["prediction"]) < 0.05, f"SHAP additivity broken for {shap_metric}: {wf}"
    print(f"  ✓ Triggered {len(alerts)} SHAP-grounded alerts & verified Waterfall/Beeswarm/Dependence across Linear/Tree/Gradient SHAP.")


def test_logging_ledgers():
    print("[TEST 6/6] Testing All Audit Ledgers & PKT Timestamps...")
    f_logs = read_ledger_records(FORECAST_LEDGER_FILE, limit=3)
    a_logs = read_ledger_records(AGENT_CALL_LOG_FILE, limit=3)
    d_logs = read_ledger_records(DRIFT_LOG_FILE, limit=3)
    assert len(f_logs) > 0 and len(a_logs) > 0 and len(d_logs) > 0, "Ledgers missing entries!"
    assert "+05:00" in f_logs[-1]["timestamp"], "Forecast ledger timestamp not PKT!"

    # Verify source provenance & primary outage logging into drift_log in isolated temp directory
    import tempfile
    from unittest.mock import patch
    import feature_pipeline as _fp
    import utils as _u

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_csv = os.path.join(tmpdir, "fs.csv")
        tmp_prov = os.path.join(tmpdir, "prov.jsonl")
        tmp_drift = os.path.join(tmpdir, "drift.jsonl")
        pd.read_csv(os.path.join(CACHE_DIR, "feature_store_cache.csv")).to_csv(tmp_csv, index=False)
        with (
            patch.object(_fp, "FEATURE_STORE_CSV", tmp_csv),
            patch.object(_u, "SOURCE_PROVENANCE_FILE", tmp_prov),
            patch.object(_u, "DRIFT_LOG_FILE", tmp_drift),
            patch.object(_fp, "get_secret", side_effect=lambda k, default="": "dummy_key" if k in ("OPENWEATHER_API_KEY", "AQICN_API_TOKEN") else default),
            patch.object(_fp, "fetch_raw_openweather", return_value={"source": "Open-Meteo_Live", "temperature": 5.0, "humidity": 70.0, "wind_speed": 2.0, "wind_deg": 240.0, "precipitation": 0.0, "uv_index": 0.0, "open_meteo_aqi": 52.0}),
            patch.object(_fp, "fetch_raw_aqicn", return_value={"source": "Open-Meteo_Live", "aqi": 52.0}),
            patch.object(_fp, "fetch_open_meteo_history", return_value=None),
        ):
            _fp.run_feature_pipeline(TARGET_CITY, skip_hopsworks_write=True)
        prov_recs = read_ledger_records(tmp_prov, limit=2)
        outage_recs = read_ledger_records(tmp_drift, limit=2)
        assert prov_recs and prov_recs[-1]["backup_used"] is True and prov_recs[-1]["aqi_source"] == "Open-Meteo_Live", f"Provenance log mismatch: {prov_recs}"
        assert outage_recs and "Source Outage" in outage_recs[-1]["drift_type"] and "Backup Fallback" in outage_recs[-1]["drift_type"] and "Fallback Active" in outage_recs[-1]["action"], f"Drift outage log mismatch: {outage_recs}"

    print("  ✓ Forecast, Agent Call, Drift (incl. Source Outage), and Source Provenance Ledgers verified in PKT.")


def test_tiered_imputation_and_peak_validation():
    print("[TEST 7/7] Testing Tiered Gap Imputation (1-3h Log-AQI, 4-24h Yesterday, >24h Drop) & Peak Validation...")
    df = pd.read_csv(os.path.join(CACHE_DIR, "feature_store_cache.csv"))
    block = df.tail(80).copy().reset_index(drop=True)
    for c in ["aqi_is_imputed", "temperature_is_imputed", "is_imputed"]:
        if c in block.columns:
            block[c] = 0

    # Inject 2h short gap (indices 10-11), 6h medium gap (indices 35-40), and 26h long gap (indices 48-73)
    block.loc[10:11, "aqi"] = float("nan")
    block.loc[35:40, "aqi"] = float("nan")
    block.loc[48:73, "aqi"] = float("nan")
    imputed, summary = apply_tiered_imputation(block)

    assert summary["short_gaps_imputed"] >= 2, "Short 1-3h gap was not imputed!"
    assert summary["medium_gaps_imputed"] >= 6, "Medium 4-24h gap was not imputed!"
    assert summary["long_gap_cells_unfilled"] == 26, f"Expected 26 unfilled >24h cells, got {summary['long_gap_cells_unfilled']}"
    assert imputed.loc[10:11, "aqi_is_imputed"].eq(1).all(), "is_imputed flag missing for short gap!"
    assert imputed.loc[35:40, "aqi_is_imputed"].eq(1).all(), "is_imputed flag missing for medium gap!"
    # Confirm medium gap used same hour yesterday (shift 24)
    assert abs(float(imputed.loc[36, "aqi"]) - float(block.loc[12, "aqi"])) < 1e-6, "Medium gap did not use same-hour-yesterday!"
    # Confirm >24h long gap remained NaN and is dropped by compute_engineered_features
    assert imputed.loc[48:73, "aqi"].isna().all(), ">24h long gap was fabricated instead of left NaN!"
    dropped_df = compute_engineered_features(block)
    assert len(dropped_df) < len(block), ">24h long gap rows were not excluded!"

    # Validate imputation quality & high-AQI peak preservation
    val_metrics = validate_imputation_quality(df)
    assert val_metrics["short_gap_hours_tested"] > 0 and val_metrics["medium_gap_hours_tested"] > 0
    assert val_metrics["peak_hours_tested"] > 0, "Expected high-AQI (>=140) peak hours in validation!"
    assert val_metrics["peak_near_alert_recall_pct"] >= 70.0, f"High-AQI peaks smoothed excessively: {val_metrics}"

    # Verify statistical EDA diagnostics (Five-Number Summary + Skewness + Spearman + ANOVA/Kruskal p < 0.05)
    summary_df = compute_summary_statistics(df)
    for col_name in ("Q1 (25%)", "Median", "Q3 (75%)", "IQR", "Skewness", "Tail/Outlier %"):
        assert col_name in summary_df.columns, f"Missing statistical column {col_name} in summary stats!"
    sp_corr = compute_correlation_matrix(df, method="spearman")
    assert sp_corr.shape == (6, 6) and abs(float(sp_corr.loc["temperature", "temperature"]) - 1.0) < 1e-6, "Spearman correlation check failed!"
    vt_df = compute_variance_tests(df)
    assert len(vt_df) == 6 and vt_df.loc[vt_df["Metric"] == "TEMPERATURE", "Cycles Verified (p < 0.05)"].iloc[0].startswith("✅"), f"Seasonal/diurnal ANOVA test failed: {vt_df}"

    # Verify monthly seasonal aggregation covers all 12 months cleanly
    monthly_df = compute_monthly_seasonality(df)
    assert len(monthly_df) == 12 and "temperature" in monthly_df.columns, f"Monthly seasonality check failed: {monthly_df}"
    print(
        f"  ✓ Tiered Imputation & Peak Validation passed! "
        f"1-3h Log-AQI RMSE={val_metrics['short_aqi_log_rmse']} (Linear={val_metrics['short_aqi_linear_rmse']}), "
        f"Peak (>=140) Recall={val_metrics['peak_alert_recall_pct']}% / Near-Alert={val_metrics['peak_near_alert_recall_pct']}%"
    )


def test_tool_calling_copilot():
    print("[TEST 8/8] Testing Tool-Calling Weather Copilot (@tool loop, Bounded Memory & Offline Fallback)...")
    sample_state = {"forecast": {"temperature": 10.5, "aqi": 45.0, "humidity": 55.0, "wind_speed": 3.5, "uv_index": 1.4, "precipitation": 0.0, "rain_probability": 5.0}, "alerts": [], "data_drift_score": 0.35, "model_drift_score": 0.85, "drift_detected": False, "schema_verified": True}
    live_res = ask_agentweather_copilot(
        "Explain temperature drivers using SHAP and check which model is champion for temperature.",
        state=sample_state,
        chat_history=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello! Ready to inspect New York telemetry."}],
    )
    assert live_res.get("answer") and len(live_res.get("tools_used", [])) >= 1, f"Copilot tool retrieval failed: {live_res}"

    offline_shap = ask_agentweather_copilot("Why did temperature predict this value in SHAP?", state=sample_state, skip_llm=True)
    assert offline_shap["used_llm"] is False and "get_shap_explainability_tool" in offline_shap["tools_used"], "Offline SHAP copilot fallback failed!"
    offline_models = ask_agentweather_copilot("Which champion model won RMSE benchmark?", state=sample_state, skip_llm=True)
    assert "get_model_tournament_tool" in offline_models["tools_used"] and "RMSE" in offline_models["answer"], "Offline benchmark copilot fallback failed!"
    offline_seasonal = ask_agentweather_copilot("  <script>alert(1)</script> Show monthly   seasonal weather summary  ", state=sample_state, skip_llm=True)
    assert "get_seasonal_summary_tool" in offline_seasonal["tools_used"], "Offline seasonal copilot routing failed!"
    seasonal_res = get_seasonal_summary_tool.invoke({"metric": "temperature"})
    assert "monthly_averages" in seasonal_res, "Seasonal summary tool returned unexpected schema!"

    # Verify ContextVar session isolation (simulated state must never bleed into subsequent state=None request)
    sim_only_state = {"forecast": {"temperature": 39.9, "aqi": 299.0}, "alerts": [{"metric": "AQI"}], "drift_detected": True}
    ask_agentweather_copilot("Summarize current forecast", state=sim_only_state, skip_llm=True)
    isolated_next = ask_agentweather_copilot("Summarize current forecast", state=None, skip_llm=True)
    assert "39.9" not in isolated_next["answer"] and "299.0" not in isolated_next["answer"], "Copilot ContextVar isolation leaked prior state!"
    print(f"  ✓ Copilot verified (used_llm={live_res['used_llm']}, tools={live_res['tools_used']}) + offline tool & ContextVar isolation passed!")


if __name__ == "__main__":
    print("=== STARTING AGENTWEATHER FULL SYSTEM VERIFICATION (NEW YORK) ===")
    test_live_data_ingestion()
    test_feature_store_crud_and_integrity()
    test_champion_models_benchmark()
    test_langgraph_and_pkt_timezone()
    test_hazard_alerts_and_shap_edge_cases()
    test_logging_ledgers()
    test_tiered_imputation_and_peak_validation()
    test_tool_calling_copilot()
    print("=== ALL 8/8 VERIFICATION SUITES PASSED (100% HEALTHY) ===")
