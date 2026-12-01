"""
AgentWeather Production Dashboard (Streamlit)
Target City: New York, USA (40.7128° N, -74.0060° W)
Timezone: Pakistan Standard Time (Asia/Karachi, UTC+05:00)

Features:
- 24-Hour Forecasts for all 6 metrics (AQI, Temp, Precip + Rain Prob, Humidity, UV, Wind)
- News-Style Weather Report & Agent Activity Panel with Targeted Hazard Alerts
- 3-Family Model Tournament (SARIMAX vs RidgeCV/RF vs PyTorch LSTM vs 24h Naive Baseline)
- EDA across all 6 metrics + Global & Local SHAP Explainability
- Data Drift, Model Drift, Agent Call Logs & Failure Log Observability
"""
import os
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from graph import run_agentweather_graph
from explainability import compute_shap_importance, compute_local_shap_explanation
from eda import (
    get_eda_dataset,
    compute_summary_statistics,
    compute_correlation_matrix,
    compute_diurnal_profiles,
)
from utils import (
    TARGET_CITY,
    TARGET_LAT,
    TARGET_LON,
    get_pkt_now,
    get_hopsworks_project,
    read_ledger_records,
    FORECAST_LEDGER_FILE,
    AGENT_CALL_LOG_FILE,
    FAILURE_LOG_FILE,
    DRIFT_LOG_FILE,
    CACHE_DIR,
)

st.set_page_config(page_title="AgentWeather | New York", page_icon="🌤️", layout="wide")

# Header & Live PKT Clock
pkt_now = get_pkt_now()
col_h1, col_h2 = st.columns([3.2, 1])
with col_h1:
    st.title("🌤️ AgentWeather: New York Weather & AQI System")
    st.caption(
        f"10Pearls SHINE Cohort 10 | Target: **{TARGET_CITY}, USA** (`{TARGET_LAT}° N, {TARGET_LON}° W`) | 2-Year Open-Meteo Archive + Live APIs"
    )
with col_h2:
    st.metric("System Time (PKT)", pkt_now.strftime("%I:%M %p"), pkt_now.strftime("%d %b %Y (UTC+5)"))

# Sidebar Status & Controls (Strictly Essential)
st.sidebar.header("🕹️ Pipeline Control")
st.sidebar.info(f"**Target City:** {TARGET_CITY}, USA\n\n**Feature Store:** Hopsworks (`Agent_Weather1`)")
refresh_btn = st.sidebar.button("🔄 Run LangGraph Agent Cycle", use_container_width=True)

if refresh_btn or "agent_state" not in st.session_state:
    with st.spinner("Running LangGraph Pipeline (Forecast ➔ Alert ➔ Weather Report ➔ Drift)..."):
        try:
            st.session_state["agent_state"] = run_agentweather_graph(TARGET_CITY)
        except Exception as e:
            st.error(f"Pipeline execution error: {e}")
            st.stop()

state = st.session_state["agent_state"]
forecast = state.get("forecast", {})
trajectory = state.get("forecast_trajectory", [])
df_traj = pd.DataFrame(trajectory) if trajectory else pd.DataFrame()

if not df_traj.empty:
    st.sidebar.download_button(
        label="📥 Export 24h Forecast (CSV)",
        data=df_traj.to_csv(index=False).encode("utf-8"),
        file_name="new_york_24h_forecast.csv",
        mime="text/csv",
        use_container_width=True,
    )

# 1. Six Core Metric KPI Cards
st.subheader("📊 24-Hour Ahead Forecast — New York")
k1, k2, k3 = st.columns(3)
k4, k5, k6 = st.columns(3)

aqi_val = forecast.get("aqi", 40)
aqi_label = "Good" if aqi_val <= 50 else "Moderate" if aqi_val <= 100 else "Unhealthy (Sensitive)" if aqi_val <= 150 else "Hazardous"
k1.metric("Air Quality Index (AQI)", f"{aqi_val:.0f}", delta=aqi_label, delta_color="inverse")
k2.metric("Temperature (°C)", f"{forecast.get('temperature', 10.0):.1f} °C", "24h Horizon")
k3.metric("Precipitation & Rain Prob.", f"{forecast.get('precipitation', 0.0):.1f} mm", f"{forecast.get('rain_probability', 5):.0f}% Rain Chance")

k4.metric("Relative Humidity", f"{forecast.get('humidity', 60):.0f} %", "Atmospheric Moisture")
k5.metric("UV Solar Index", f"{forecast.get('uv_index', 2.0):.1f}", "Solar Exposure")
k6.metric("Wind Speed & Direction", f"{forecast.get('wind_speed', 4.0):.1f} m/s", f"{forecast.get('wind_deg', 270):.0f}° Vector")

st.divider()

# 2. Clean 4-Tab Industry Dashboard
tab_main, tab_models, tab_xai, tab_obs = st.tabs([
    "🎙️ Forecast, News Report & Alerts",
    "🏆 3-Family Model Tournament",
    "🔬 EDA & SHAP Explainability",
    "🛡️ Drift & Agent Observability",
])

with tab_main:
    col_rep, col_alt = st.columns([1.25, 1])
    with col_rep:
        st.markdown(state.get("weather_report", "Report pending..."))
    with col_alt:
        st.markdown("### 🚨 Agent Activity & Hazard Alerts")
        alerts = state.get("alerts", [])
        if alerts:
            for a in alerts:
                st.warning(f"**[{a['level']}]** (*{a['target_group']}*) — {a['message']}\n\n*Action:* {a['recommendation']}")
        else:
            st.success("✅ No environmental hazards triggered across all 6 metrics.")
        st.markdown("**LangGraph Execution Trace:**")
        st.json(state.get("agent_logs", []))

    st.divider()
    st.subheader("📈 24-Hour Hourly Forecast Trajectory (PKT)")
    if not df_traj.empty:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(px.line(df_traj, x="hour_offset", y=["temperature", "humidity"], title="Temperature (°C) & Humidity (%)", markers=True), use_container_width=True)
        with c2:
            st.plotly_chart(px.area(df_traj, x="hour_offset", y="aqi", title="Air Quality Index (US AQI)", color_discrete_sequence=["#f59e0b"]), use_container_width=True)
        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(px.bar(df_traj, x="hour_offset", y="wind_speed", title="Wind Speed (m/s)", color_discrete_sequence=["#14b8a6"]), use_container_width=True)
        with c4:
            st.plotly_chart(px.line(df_traj, x="hour_offset", y="uv_index", title="Solar UV Index", markers=True, color_discrete_sequence=["#ef4444"]), use_container_width=True)

with tab_models:
    st.subheader("🏆 3-Family Model Tournament vs 24h Naive Baseline")
    st.caption("Chronological Split: 70% Train | 15% Validation | 15% Out-of-Sample Test • Families: Statistical (SARIMAX), Classical ML (RidgeCV / Random Forest), Deep Learning (PyTorch LSTM)")
    report_file = os.path.join(CACHE_DIR, "training_report.joblib")
    if os.path.exists(report_file):
        try:
            report = joblib.load(report_file)
            rows = []
            for m, d in report.items():
                c_s = d["champion_scores"]
                n_s = d["naive_baseline_scores"]
                t_s = d.get("test_scores", {})
                rows.append({
                    "Metric": m.upper(),
                    "Champion Model": d["champion_model"],
                    "Val RMSE (Champ / Naive)": f"{c_s['rmse']} / {n_s['rmse']}",
                    "Val MAE (Champ / Naive)": f"{c_s['mae']} / {n_s['mae']}",
                    "Val R² (Champ / Naive)": f"{c_s['r2']} / {n_s['r2']}",
                    "Out-of-Sample Test RMSE": t_s.get("rmse", "-"),
                    "Improvement": f"+{d['improvement_pct']}%",
                    "Registry": "✅ Updated" if d.get("replaced_registry") else "🛡️ Retained",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

            sel_m = st.selectbox("Inspect 3-Family Breakdown for Metric:", list(report.keys()))
            if sel_m and "all_families" in report[sel_m]:
                fam_df = pd.DataFrame(report[sel_m]["all_families"]).T.reset_index()
                fam_df.columns = ["Model Family", "Validation RMSE", "Validation MAE", "Validation R²"]
                st.dataframe(fam_df, use_container_width=True)
        except Exception as e:
            st.error(f"Could not load model benchmarks: {e}")
    else:
        st.info("Run `python training_pipeline.py` to generate benchmarks.")

with tab_xai:
    st.subheader("🔬 Exploratory Data Analysis & SHAP Explainability (2-Year Dataset)")
    try:
        df_eda = get_eda_dataset()
        e1, e2 = st.columns(2)
        with e1:
            st.markdown("**1. Descriptive Statistics (All 6 Metrics)**")
            st.dataframe(compute_summary_statistics(df_eda), use_container_width=True)
        with e2:
            st.markdown("**2. Feature Correlation Matrix**")
            st.plotly_chart(px.imshow(compute_correlation_matrix(df_eda), text_auto=True, color_continuous_scale="RdBu_r", aspect="auto"), use_container_width=True)

        dist_m = st.selectbox("3. Inspect Historical Distribution:", ["temperature", "humidity", "aqi", "uv_index", "wind_speed", "precipitation"], key="eda_d")
        st.plotly_chart(px.histogram(df_eda.tail(3000), x=dist_m, nbins=35, title=f"New York Distribution: {dist_m.upper()}", color_discrete_sequence=["#38bdf8"]), use_container_width=True)

        st.divider()
        shap_m = st.selectbox("4. SHAP Model Explanation Metric:", ["temperature", "humidity", "aqi", "uv_index", "wind_speed", "precipitation"], key="shap_m")
        s1, s2 = st.columns(2)
        with s1:
            g_shap = compute_shap_importance(shap_m)
            if not g_shap.empty:
                st.plotly_chart(px.bar(g_shap.head(8).iloc[::-1], x="Mean |SHAP Value|", y="Feature", orientation="h", title=f"Global SHAP Importance ({shap_m.upper()})", color="Mean |SHAP Value|", color_continuous_scale="Viridis"), use_container_width=True)
        with s2:
            l_shap = compute_local_shap_explanation(shap_m)
            if not l_shap.empty:
                st.plotly_chart(px.bar(l_shap.head(8).iloc[::-1], x="SHAP Contribution", y="Feature", orientation="h", title=f"Latest Prediction Local Push ({shap_m.upper()})", color="SHAP Contribution", color_continuous_scale="RdBu"), use_container_width=True)

        st.markdown("**5. Diurnal Hourly Averages (New York)**")
        st.line_chart(compute_diurnal_profiles(df_eda)[["temperature", "humidity", "wind_speed"]])
    except Exception as e:
        st.warning(f"EDA/SHAP display paused: {e}")

with tab_obs:
    st.subheader("🛡️ Drift Surveillance, Agent Calls & Failure Logs")
    d1, d2, d3 = st.columns(3)
    d1.metric("Data Drift (KS vs 30d)", f"{state.get('data_drift_score', 0.0):.3f}", "Threshold: < 0.65")
    d2.metric("Model Error Drift", f"{state.get('model_drift_score', 0.0):.3f}", "Threshold: < 1.50")
    d3.metric("Retrain Status", "TRIGGERED" if state.get("drift_detected") else "HEALTHY (IDLE)")

    o1, o2 = st.columns(2)
    with o1:
        st.markdown("**Drift Log (`drift_log.jsonl`)**")
        st.json(read_ledger_records(DRIFT_LOG_FILE, limit=5))
        st.markdown("**Forecast Ledger (`forecast_ledger.jsonl`)**")
        st.json(read_ledger_records(FORECAST_LEDGER_FILE, limit=3))
    with o2:
        st.markdown("**Agent Call Log (`agent_calls.jsonl`)**")
        st.json(read_ledger_records(AGENT_CALL_LOG_FILE, limit=5))
        st.markdown("**Failed Agent Calls (`failure_log.jsonl`)**")
        fails = read_ledger_records(FAILURE_LOG_FILE, limit=5)
        if fails:
            st.error(f"{len(fails)} failed call(s) logged (Fallback handled safely).")
            st.json(fails)
        else:
            st.success("Zero failed agent calls recorded.")
