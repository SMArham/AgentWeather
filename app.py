"""
AgentWeather Production Dashboard (Streamlit)
Industry-Standard UI featuring:
- Live PKT (Asia/Karachi) Timezone Sync
- 24-Hour Forecasts for all 6 metrics (with Rain Probability & Wind Vector)
- Unified LangGraph Multi-Agent Reasoning & Hazard Advisories
- 3-Family Model Tournament (SARIMAX vs Ridge/RF vs PyTorch LSTM vs 24h Naive Baseline)
- Interactive Plotly Visualizations, EDA & SHAP Explainability
- Drift Events, Agent Call Logs & Failed Call Observability
"""
import os
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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
    CITY_COORDS,
    get_pkt_now,
    read_ledger_records,
    FORECAST_LEDGER_FILE,
    AGENT_CALL_LOG_FILE,
    FAILURE_LOG_FILE,
    DRIFT_LOG_FILE,
    CACHE_DIR,
)

st.set_page_config(page_title="AgentWeather | Autonomous AI Forecasting", page_icon="🌤️", layout="wide")

# Header & Live PKT Timezone Clock
pkt_now = get_pkt_now()
col_head1, col_head2 = st.columns([3, 1])
with col_head1:
    st.title("🌤️ AgentWeather: Autonomous Weather & AQI System")
    st.caption("10Pearls SHINE Internship — Data Science Cohort 10 | Serverless MLOps + LangGraph Multi-Agent Stack")
with col_head2:
    st.metric("System Time (PKT)", pkt_now.strftime("%I:%M %p"), pkt_now.strftime("%d %b %Y (UTC+5)"))

# Sidebar Control Center
st.sidebar.image("https://img.shields.io/badge/Production-v1.0%20Live-brightgreen", width=160)
st.sidebar.header("🕹️ Control Center")
selected_city = st.sidebar.selectbox("Target City", ["New York", "Karachi", "Lahore", "Islamabad"], index=0)
lat, lon = CITY_COORDS.get(selected_city, (40.7128, -74.0060))
st.sidebar.caption(f"📍 Coordinates: {lat}° N, {lon}° E ({selected_city})")

refresh_btn = st.sidebar.button("🔄 Execute LangGraph Agent Cycle", use_container_width=True)

if refresh_btn or "agent_state" not in st.session_state or st.session_state.get("active_city") != selected_city:
    with st.spinner(f"Running LangGraph StateGraph for {selected_city} (Forecast ➔ Alert ➔ Report ➔ Drift)..."):
        try:
            st.session_state["agent_state"] = run_agentweather_graph(selected_city)
            st.session_state["active_city"] = selected_city
        except Exception as e:
            st.error(f"Pipeline execution error: {e}")
            st.stop()

state = st.session_state["agent_state"]
forecast = state.get("forecast", {})
trajectory = state.get("forecast_trajectory", [])
df_traj = pd.DataFrame(trajectory) if trajectory else pd.DataFrame()

if not df_traj.empty:
    st.sidebar.download_button(
        label="📥 Download 24h Forecast (CSV)",
        data=df_traj.to_csv(index=False).encode("utf-8"),
        file_name=f"{selected_city.lower().replace(' ', '_')}_24h_forecast.csv",
        mime="text/csv",
        use_container_width=True,
    )

# 1. Six Core Metric KPI Cards
st.subheader(f"📊 24-Hour Ahead Forecast Snapshot — {selected_city}")
k1, k2, k3 = st.columns(3)
k4, k5, k6 = st.columns(3)

aqi_val = forecast.get("aqi", 50)
aqi_label = "Good" if aqi_val <= 50 else "Moderate" if aqi_val <= 100 else "Unhealthy (Sensitive)" if aqi_val <= 150 else "Hazardous"
k1.metric("Air Quality Index (AQI)", f"{aqi_val:.0f}", delta=aqi_label, delta_color="inverse")
k2.metric("Temperature (°C)", f"{forecast.get('temperature', 15.0):.1f} °C", "24h Horizon")
k3.metric("Precipitation & Rain Prob.", f"{forecast.get('precipitation', 0.0):.1f} mm", f"{forecast.get('rain_probability', 10):.0f}% Rain Chance")

k4.metric("Relative Humidity", f"{forecast.get('humidity', 60):.0f} %", "Atmospheric Moisture")
k5.metric("UV Solar Index", f"{forecast.get('uv_index', 2.0):.1f}", "Solar Exposure")
k6.metric("Wind Speed & Direction", f"{forecast.get('wind_speed', 4.0):.1f} m/s", f"{forecast.get('wind_deg', 240):.0f}° Vector")

st.divider()

# 2. Navigation Tabs
tab_forecast, tab_agents, tab_tournament, tab_xai, tab_obs = st.tabs([
    "📈 24h Forecast Curves",
    "🎙️ Weather Report & Agent Activity",
    "🏆 3-Family Model Tournament",
    "🔬 EDA & SHAP Explainability",
    "🛡️ Drift & Failure Observability",
])

with tab_forecast:
    st.subheader(f"📈 Hourly 24-Hour Trajectory ({selected_city} — PKT Timezone)")
    if not df_traj.empty:
        c1, c2 = st.columns(2)
        with c1:
            fig_temp = px.line(df_traj, x="hour_offset", y=["temperature", "humidity"], title="Temperature (°C) & Humidity (%)", markers=True)
            st.plotly_chart(fig_temp, use_container_width=True)
        with c2:
            fig_aqi = px.area(df_traj, x="hour_offset", y="aqi", title="Air Quality Index (US AQI) Trajectory", color_discrete_sequence=["#f59e0b"])
            st.plotly_chart(fig_aqi, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            fig_wind = px.bar(df_traj, x="hour_offset", y="wind_speed", title="Wind Speed (m/s) Profile", color_discrete_sequence=["#14b8a6"])
            st.plotly_chart(fig_wind, use_container_width=True)
        with c4:
            fig_uv = px.line(df_traj, x="hour_offset", y="uv_index", title="Solar UV Index Curve", markers=True, color_discrete_sequence=["#ef4444"])
            st.plotly_chart(fig_uv, use_container_width=True)
    else:
        st.info("No trajectory records available.")

with tab_agents:
    col_rep, col_act = st.columns([1.25, 1])
    with col_rep:
        st.markdown(state.get("weather_report", "Report pending..."))
    with col_act:
        st.markdown("### 🚨 Agent Activity & Hazard Alerts")
        alerts = state.get("alerts", [])
        if alerts:
            for a in alerts:
                st.warning(f"**[{a['level']}]** ({a['target_group']}) — {a['message']}\n\n*Action:* {a['recommendation']}")
        else:
            st.success("✅ No environmental hazards triggered across all 6 metrics.")

        st.markdown("### 🔄 LangGraph Node Trace")
        st.json(state.get("agent_logs", []))

with tab_tournament:
    st.subheader("🏆 3-Family Model Tournament vs 24h Naive Baseline")
    st.caption("Families: Statistical (SARIMAX) • Classical ML (Ridge / Random Forest) • Deep Learning (PyTorch LSTM)")
    report_file = os.path.join(CACHE_DIR, "training_report.joblib")
    if os.path.exists(report_file):
        report = joblib.load(report_file)
        rows = []
        for m, d in report.items():
            c_s = d["champion_scores"]
            n_s = d["naive_baseline_scores"]
            rows.append({
                "Metric": m.upper(),
                "Champion Model": d["champion_model"],
                "RMSE (Champ / Naive)": f"{c_s['rmse']} / {n_s['rmse']}",
                "MAE (Champ / Naive)": f"{c_s['mae']} / {n_s['mae']}",
                "R² (Champ / Naive)": f"{c_s['r2']} / {n_s['r2']}",
                "Improvement": f"+{d['improvement_pct']}%" if d["improvement_pct"] > 0 else f"{d['improvement_pct']}%",
                "Registry Status": "✅ Updated" if d.get("replaced_registry") else "🛡️ Retained Prior",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        selected_metric_detail = st.selectbox("Inspect All 3 Families for Metric:", list(report.keys()))
        if selected_metric_detail and "all_families" in report[selected_metric_detail]:
            fam_df = pd.DataFrame(report[selected_metric_detail]["all_families"]).T.reset_index()
            fam_df.columns = ["Model Family", "RMSE", "MAE", "R²"]
            st.dataframe(fam_df, use_container_width=True)
    else:
        st.info("Run `python training_pipeline.py` to populate model tournament metrics.")

with tab_xai:
    st.subheader("🔬 Exploratory Data Analysis & SHAP Explainability")
    try:
        df_eda = get_eda_dataset()

        col_e1, col_e2 = st.columns(2)
        with col_e1:
            st.markdown("**1. Descriptive Statistics (2-Year Dataset)**")
            st.dataframe(compute_summary_statistics(df_eda), use_container_width=True)
        with col_e2:
            st.markdown("**2. Feature Correlation Heatmap**")
            corr = compute_correlation_matrix(df_eda)
            fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", aspect="auto")
            st.plotly_chart(fig_corr, use_container_width=True)

        st.markdown("**3. Metric Distribution Explorer**")
        dist_metric = st.selectbox("Inspect Distribution for Metric:", ["temperature", "humidity", "aqi", "uv_index", "wind_speed", "precipitation"], key="eda_dist")
        fig_hist = px.histogram(df_eda.tail(2000), x=dist_metric, nbins=35, title=f"Historical Distribution: {dist_metric.upper()}", color_discrete_sequence=["#38bdf8"])
        st.plotly_chart(fig_hist, use_container_width=True)

        st.divider()
        st.markdown("**4. SHAP Model Explainability (Global & Local Attribution)**")
        shap_metric = st.selectbox("Select Metric for SHAP Explanation:", ["temperature", "humidity", "aqi", "uv_index", "wind_speed", "precipitation"], key="shap_sel")
        s_col1, s_col2 = st.columns(2)
        with s_col1:
            shap_df = compute_shap_importance(shap_metric)
            if not shap_df.empty:
                fig_shap = px.bar(
                    shap_df.head(8).iloc[::-1],
                    x="Mean |SHAP Value|",
                    y="Feature",
                    orientation="h",
                    title=f"Global Feature Importance ({shap_metric.upper()})",
                    color="Mean |SHAP Value|",
                    color_continuous_scale="Viridis",
                )
                st.plotly_chart(fig_shap, use_container_width=True)
        with s_col2:
            local_df = compute_local_shap_explanation(shap_metric)
            if not local_df.empty:
                fig_local = px.bar(
                    local_df.head(8).iloc[::-1],
                    x="SHAP Contribution",
                    y="Feature",
                    orientation="h",
                    title=f"Latest Forecast Local Push ({shap_metric.upper()})",
                    color="SHAP Contribution",
                    color_continuous_scale="RdBu",
                )
                st.plotly_chart(fig_local, use_container_width=True)

        st.markdown("**5. Diurnal Cycle Profile (Hourly Averages)**")
        diurnal_df = compute_diurnal_profiles(df_eda)
        st.line_chart(diurnal_df[["temperature", "humidity", "wind_speed"]])
    except Exception as e:
        st.warning(f"EDA/SHAP calculation paused: {e}")

with tab_obs:
    st.subheader("🛡️ Drift Surveillance, Agent Calls & Failure Logs")
    d1, d2, d3 = st.columns(3)
    d1.metric("Data Drift (KS-Test)", f"{state.get('data_drift_score', 0.0):.3f}", "Threshold: < 0.45")
    d2.metric("Model Error Drift", f"{state.get('model_drift_score', 0.0):.3f}", "Threshold: < 1.50")
    d3.metric("Retrain Status", "ACTIVE" if state.get("drift_detected") else "HEALTHY (IDLE)")

    col_l1, col_l2 = st.columns(2)
    with col_l1:
        st.markdown("**Recent Drift Events (`drift_log.jsonl`)**")
        st.json(read_ledger_records(DRIFT_LOG_FILE, limit=5))
        st.markdown("**Forecast Ledger (`forecast_ledger.jsonl`)**")
        st.json(read_ledger_records(FORECAST_LEDGER_FILE, limit=3))
    with col_l2:
        st.markdown("**Agent Call Logs (`agent_calls.jsonl`)**")
        st.json(read_ledger_records(AGENT_CALL_LOG_FILE, limit=5))
        st.markdown("**Failed Agent Calls (`failure_log.jsonl`)**")
        failures = read_ledger_records(FAILURE_LOG_FILE, limit=5)
        if failures:
            st.error(f"{len(failures)} failed LLM/agent call(s) logged (Fallback activated).")
            st.json(failures)
        else:
            st.success("Zero failed agent calls recorded.")
