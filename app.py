"""
AgentWeather Production Dashboard (Streamlit)
Target City: New York, USA (40.7128° N, -74.0060° W)
Timezone: Pakistan Standard Time (Asia/Karachi, UTC+05:00)

Features:
- 24-Hour Forecasts for all 6 metrics (AQI, Temp, Precip + Rain Prob, Humidity, UV, Wind)
- News-Style Weather Report & Agent Activity Panel with Targeted Hazard Alerts
- 4-Family Model Tournament (SARIMAX vs RidgeCV/RF/HistGB vs PyTorch LSTM vs Ridge+HistGB Ensemble vs 24h Naive Baseline)
- EDA across all 6 metrics + Global & Local SHAP Explainability
- Data Drift, Model Drift, Agent Call Logs & Failure Log Observability
"""
import importlib
import os
import re
import sys
import time
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


def _sync_hot_reloaded_modules() -> bool:
    """Reloads modified local modules in dependency order across Streamlit Cloud git-pull hot reloads."""
    ordered_mods = (
        "utils", "state", "models_zoo",
        "feature_pipeline", "eda", "explainability", "training_pipeline",
        "forecast_agent", "alert_agent", "weather_report_agent", "drift_agent", "copilot_agent",
        "graph",
    )
    app_dir = os.path.dirname(os.path.abspath(__file__))
    mtimes = getattr(sys, "_agentweather_mtimes", None)
    if mtimes is None:
        mtimes = {}
        setattr(sys, "_agentweather_mtimes", mtimes)

    any_reloaded = False
    for mod_name in ordered_mods:
        mod_path = os.path.join(app_dir, f"{mod_name}.py")
        if not os.path.exists(mod_path):
            continue
        cur_mtime = os.path.getmtime(mod_path)
        prev_mtime = mtimes.get(mod_name)
        mod_obj = sys.modules.get(mod_name)
        if mod_obj is not None and (any_reloaded or prev_mtime is None or cur_mtime > prev_mtime + 1e-6):
            try:
                importlib.reload(mod_obj)
                any_reloaded = True
            except Exception:
                pass
        mtimes[mod_name] = cur_mtime
    return any_reloaded


_HOT_RELOADED = _sync_hot_reloaded_modules()
from graph import run_agentweather_graph
from alert_agent import _rule_based_alerts
from weather_report_agent import run_weather_report_agent
from drift_agent import run_drift_agent
from copilot_agent import ask_agentweather_copilot
from explainability import compute_shap_full_bundle
from feature_pipeline import validate_imputation_quality
from eda import (
    get_eda_dataset,
    compute_summary_statistics,
    compute_correlation_matrix,
    compute_variance_tests,
    compute_diurnal_profiles,
    compute_monthly_seasonality,
    get_monthly_boxplot_frame,
    compute_autocorrelation_profile,
    SQL_PRESET_QUERIES,
    run_readonly_sql_analytics,
)
from utils import (
    TARGET_CITY,
    TARGET_LAT,
    TARGET_LON,
    get_pkt_now,
    read_merged_ledger_records,
    sanitize_error,
    FORECAST_LEDGER_FILE,
    AGENT_CALL_LOG_FILE,
    FAILURE_LOG_FILE,
    DRIFT_LOG_FILE,
    CACHE_DIR,
)

st.set_page_config(page_title="AgentWeather | New York", page_icon="●", layout="wide")


def _strip_ui_emojis(text: str) -> str:
    """Removes decorative symbol/emoji prefixes while preserving Markdown formatting."""
    return re.sub(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]+ ?", "", str(text or "")).strip()


def _short_feat_label(raw: str, max_len: int = 18) -> str:
    """Shortens long lag/rolling feature names cleanly for chart axes while keeping hover intact."""
    txt = str(raw or "")
    for src, dst in (
        ("temperature", "temp"),
        ("humidity", "hum"),
        ("precipitation", "precip"),
        ("wind_speed", "wind"),
        ("rolling_", "roll_"),
        ("lag_", "t-"),
    ):
        txt = txt.replace(src, dst)
    txt = txt.replace(" = ", "=")
    return txt if len(txt) <= max_len else txt[: max_len - 1] + "…"


def _style_plotly_fig(
    fig: go.Figure,
    title: str = "",
    height: int | None = None,
    show_legend: bool | None = None,
    bottom_margin: int = 60,
    left_margin: int = 48,
    right_margin: int = 28,
) -> go.Figure:
    """Applies unified Meteorological Observatory styling and symmetric spacing to Plotly charts."""
    layout_kwargs: dict = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(18, 25, 35, 0.58)",
        "font": dict(color="#CBD5E1", family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif", size=12),
        "title_font": dict(size=14, color="#EDF2F7"),
        "xaxis": dict(gridcolor="rgba(148, 163, 184, 0.10)", zerolinecolor="rgba(148, 163, 184, 0.18)", automargin=True),
        "yaxis": dict(gridcolor="rgba(148, 163, 184, 0.10)", zerolinecolor="rgba(148, 163, 184, 0.18)", automargin=True),
        "legend": dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5, bgcolor="rgba(0,0,0,0)"),
        "margin": dict(t=48, b=bottom_margin, l=left_margin, r=right_margin),
    }
    if title:
        layout_kwargs["title"] = title
    if height is not None:
        layout_kwargs["height"] = height
    if show_legend is not None:
        layout_kwargs["showlegend"] = show_legend
    fig.update_layout(**layout_kwargs)
    return fig


def _render_chart(fig: go.Figure, key: str | None = None) -> None:
    """Renders responsive Plotly figures without floating modebar collision."""
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False, "responsive": True})


@st.cache_data(ttl=300, show_spinner=False)
def _load_eda_dataset():
    return get_eda_dataset()


@st.cache_data(ttl=300, show_spinner=False)
def _load_training_report(path: str, mtime: float):
    return joblib.load(path)


@st.cache_data(ttl=300, show_spinner=False)
def _load_shap_bundle(metric: str):
    return compute_shap_full_bundle(metric)


def _apply_agent_delta(base_state: dict, delta: dict) -> dict:
    """Applies partial LangGraph node output cleanly when running Simulation Lab nodes."""
    updated = dict(base_state)
    for k, v in delta.items():
        if k == "agent_logs":
            updated["agent_logs"] = list(base_state.get("agent_logs", [])) + list(v)
        else:
            updated[k] = v
    return updated


@st.cache_data(ttl=600, show_spinner=False)
def _load_imputation_validation(df_eda: pd.DataFrame):
    return validate_imputation_quality(df_eda)


@st.cache_data(ttl=1800, show_spinner=False)
def _get_shared_agent_state(city: str) -> dict:
    """Shares live LangGraph output across visitors for 30 minutes so every browser opens instantaneously."""
    return dict(run_agentweather_graph(city))


if _HOT_RELOADED:
    st.cache_data.clear()


def _allow_action(action_key: str, cooldown_sec: int = 15, max_per_session: int = 12) -> tuple[bool, str]:
    """Per-session cooldown and cap to protect free API/LLM quotas on public dashboards."""
    history_map = st.session_state.setdefault("_action_history", {})
    timestamps = history_map.get(action_key, [])
    now = time.time()
    if len(timestamps) >= max_per_session:
        return False, "Session request limit reached. Reload page to reset."
    if timestamps and (now - timestamps[-1]) < cooldown_sec:
        wait_left = int(cooldown_sec - (now - timestamps[-1])) + 1
        return False, f"Rate limit active ({wait_left}s cooldown) to protect API quotas."
    timestamps.append(now)
    history_map[action_key] = timestamps
    return True, ""

# Observatory UI Design System: typography, KPI cards, tab styling & mobile scaling
st.markdown(
    """
    <style>
    :root {
        --aw-surface: #121923;
        --aw-surface-hover: #17202D;
        --aw-border: rgba(148, 163, 184, 0.15);
        --aw-accent: #4CC9B0;
        --aw-ink: #EDF2F7;
        --aw-muted: #8B9BB0;
    }
    .block-container {
        padding-top: 2.1rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1380px;
    }
    h1 {
        letter-spacing: -0.025em;
        font-weight: 600 !important;
        color: var(--aw-ink) !important;
        margin-bottom: 0.2rem !important;
    }
    h2, h3 {
        letter-spacing: -0.015em;
        font-weight: 600 !important;
        color: var(--aw-ink) !important;
    }
    div[data-testid="stMetric"] {
        background: var(--aw-surface);
        border: 1px solid var(--aw-border);
        border-radius: 10px;
        padding: 0.85rem 1.05rem;
        transition: border-color 160ms ease, background-color 160ms ease;
    }
    div[data-testid="stMetric"]:hover {
        border-color: rgba(76, 201, 176, 0.42);
        background: var(--aw-surface-hover);
    }
    div[data-testid="stMetricLabel"] p {
        color: var(--aw-muted) !important;
        font-size: 0.80rem !important;
        font-weight: 500 !important;
        letter-spacing: 0.02em;
        text-transform: uppercase;
    }
    div[data-testid="stMetricValue"] {
        font-variant-numeric: tabular-nums;
        font-weight: 600 !important;
        color: var(--aw-ink) !important;
    }
    div[data-testid="stDataFrame"], table {
        font-variant-numeric: tabular-nums;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.4rem;
        border-bottom: 1px solid var(--aw-border);
        padding-bottom: 0.15rem;
        overflow-x: auto;
        overflow-y: hidden;
        flex-wrap: nowrap;
        scrollbar-width: none;
        -webkit-overflow-scrolling: touch;
    }
    .stTabs [data-baseweb="tab-list"]::-webkit-scrollbar {
        display: none;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 0.55rem 0.2rem;
        font-weight: 500;
        color: var(--aw-muted);
        white-space: nowrap;
        flex-shrink: 0;
    }
    .stTabs [aria-selected="true"] {
        color: var(--aw-accent) !important;
    }
    div[data-testid="stMetric"] {
        min-width: 0;
    }
    div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"] {
        width: 100% !important;
        max-width: 100% !important;
    }
    .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
        border-radius: 8px !important;
        border: 1px solid rgba(148, 163, 184, 0.22) !important;
        background-color: #16202C !important;
        color: var(--aw-ink) !important;
        font-weight: 500 !important;
        transition: border-color 150ms ease, background-color 150ms ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
        border-color: var(--aw-accent) !important;
        background-color: #1B2838 !important;
        color: #FFFFFF !important;
    }
    .stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button[kind="primary"] {
        background-color: var(--aw-accent) !important;
        color: #071318 !important;
        border-color: var(--aw-accent) !important;
        font-weight: 600 !important;
    }
    .stButton > button[kind="primary"]:hover, [data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
        background-color: #67D7C0 !important;
        border-color: #67D7C0 !important;
    }
    [data-testid="stExpander"] {
        background: var(--aw-surface);
        border: 1px solid var(--aw-border) !important;
        border-radius: 10px !important;
    }
    section[data-testid="stSidebar"] {
        border-right: 1px solid var(--aw-border);
    }
    .stMarkdown p { overflow-wrap: anywhere; }
    @media (max-width: 992px) {
        .block-container { padding: 1.4rem 1rem !important; }
        [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
            gap: 0.75rem !important;
        }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            flex: 1 1 calc(50% - 0.75rem) !important;
            min-width: 240px !important;
        }
    }
    @media (max-width: 640px) {
        .block-container { padding: 0.9rem 0.7rem !important; }
        h1 { font-size: 1.42rem !important; }
        h2, h3 { font-size: 1.15rem !important; }
        .stTabs [data-baseweb="tab-list"] { gap: 0.9rem; }
        div[data-testid="stMetricValue"] { font-size: 1.32rem !important; overflow-wrap: anywhere; }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            flex: 1 1 100% !important;
            min-width: 100% !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header & Live PKT Clock
pkt_now = get_pkt_now()
col_h1, col_h2 = st.columns([3.2, 1])
with col_h1:
    st.title("AgentWeather — New York")
    st.caption(
        f"New York, NY ({TARGET_LAT}° N, {TARGET_LON}° W)  |  2-Year Open-Meteo Archive & Live Sensors  |  Display Timezone: PKT (UTC+5)"
    )
with col_h2:
    st.metric("Local Clock (PKT)", pkt_now.strftime("%I:%M %p"), delta=pkt_now.strftime("%d %b %Y"), delta_color="off")

# Sidebar Status & Controls
st.sidebar.header("Pipeline Controls")
st.sidebar.info(f"**Target City:** {TARGET_CITY}, USA\n\n**Feature Store:** Hopsworks (`Agent_Weather1`)")
refresh_btn = st.sidebar.button("Run LangGraph Cycle", type="primary", width="stretch")

if "agent_state" not in st.session_state:
    with st.spinner("Loading AgentWeather New York Dashboard..."):
        try:
            st.session_state["agent_state"] = dict(_get_shared_agent_state(TARGET_CITY))
        except Exception as e:
            st.error(f"Pipeline execution error: {sanitize_error(e)}")
            st.stop()
elif refresh_btn:
    allowed, msg = _allow_action("live_refresh", cooldown_sec=30, max_per_session=15)
    if not allowed:
        st.sidebar.warning(msg)
    else:
        with st.spinner("Running LangGraph Pipeline (Forecast -> Alert -> Weather Report -> Drift)..."):
            try:
                _get_shared_agent_state.clear()
                st.session_state["agent_state"] = dict(_get_shared_agent_state(TARGET_CITY))
            except Exception as e:
                st.error(f"Pipeline execution error: {sanitize_error(e)}")

state = st.session_state["agent_state"]
forecast = state.get("forecast", {})
trajectory = state.get("forecast_trajectory", [])
df_traj = pd.DataFrame(trajectory) if trajectory else pd.DataFrame()

if not df_traj.empty:
    st.sidebar.download_button(
        label="Export 24h Forecast (CSV)",
        data=df_traj.to_csv(index=False).encode("utf-8"),
        file_name="new_york_24h_forecast.csv",
        mime="text/csv",
        width="stretch",
    )

# 1. Six Core Metric KPI Cards
st.subheader("24-Hour Ahead Forecast")
k1, k2, k3 = st.columns(3)
k4, k5, k6 = st.columns(3)

aqi_val = forecast.get("aqi", 40)
aqi_label = "Good" if aqi_val <= 50 else "Moderate" if aqi_val <= 100 else "Unhealthy (Sensitive)" if aqi_val <= 150 else "Hazardous"
k1.metric("Air Quality Index (AQI)", f"{aqi_val:.0f}", delta=aqi_label, delta_color="inverse")
k2.metric("Temperature (°C)", f"{forecast.get('temperature', 10.0):.1f} °C", delta="24h Horizon", delta_color="off")
k3.metric("Precipitation & Rain Prob.", f"{forecast.get('precipitation', 0.0):.1f} mm", delta=f"{forecast.get('rain_probability', 5):.0f}% Rain Chance", delta_color="off")

k4.metric("Relative Humidity", f"{forecast.get('humidity', 60):.0f} %", delta="Atmospheric Moisture", delta_color="off")
k5.metric("UV Solar Index", f"{forecast.get('uv_index', 2.0):.1f}", delta="Solar Exposure", delta_color="off")
k6.metric("Wind Speed & Direction", f"{forecast.get('wind_speed', 4.0):.1f} m/s", delta=f"{forecast.get('wind_deg', 270):.0f}° Vector", delta_color="off")

st.divider()

# 2. Primary Workspace Tabs
tab_main, tab_models, tab_xai, tab_obs = st.tabs([
    "Forecast & Briefings",
    "Model Tournament",
    "EDA & Explainability",
    "Drift & Observability",
])

with tab_main:
    try:
        col_rep, col_alt = st.columns([1.25, 1])
        with col_rep:
            st.markdown(_strip_ui_emojis(state.get("weather_report", "Report pending...")))
            st.caption(f"Structured Schema Verified  |  Compliance Critic Score: **{state.get('report_quality_score', 100)}/100**")
        with col_alt:
            st.markdown("### Hazard Alerts & Agent Activity")
            alerts = state.get("alerts", [])
            if alerts:
                if state.get("alert_summary"):
                    st.info(f"**Safety Advisory:** {state['alert_summary']}")
                for a in alerts:
                    drv = f"\n\n*Top SHAP Drivers:* `{a['drivers']}`" if a.get("drivers") else ""
                    st.warning(f"**[{a['level']}]** (*{a['target_group']}*) — {a['message']}\n\n*Action:* {a['recommendation']}{drv}")
            else:
                st.success("No environmental hazards triggered across all 6 metrics.")
            agent_logs = state.get("agent_logs", [])
            node_names = " -> ".join(str(x.get("agent", "")) for x in agent_logs if x.get("agent"))
            if node_names:
                st.caption(f"**Executed Pipeline Nodes:** `{node_names}`")
            with st.expander("Inspect LangGraph Execution Trace (JSON)", expanded=False):
                st.json(agent_logs)

        st.divider()
        st.subheader("24-Hour Hourly Forecast Trajectory (PKT, NY Solar Physics)")
        if state.get("serving_source"):
            st.caption(f"Trajectory Engine: `{state['serving_source']}`")
        if not df_traj.empty:
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                fig_t = go.Figure()
                if "temp_upper" in df_traj.columns and "temp_lower" in df_traj.columns:
                    fig_t.add_trace(go.Scatter(x=df_traj["hour_offset"], y=df_traj["temp_upper"], mode="lines", line=dict(width=0), showlegend=False))
                    fig_t.add_trace(go.Scatter(x=df_traj["hour_offset"], y=df_traj["temp_lower"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(242,153,74,0.16)", name="Temp ±1 RMSE"))
                fig_t.add_trace(go.Scatter(x=df_traj["hour_offset"], y=df_traj["temperature"], mode="lines+markers", name="Temperature (°C)", line=dict(color="#F2994A", width=2.5), marker=dict(size=5)))
                fig_t.add_trace(go.Scatter(x=df_traj["hour_offset"], y=df_traj["humidity"], mode="lines", name="Humidity (%)", yaxis="y2", line=dict(color="#7AA2F7", dash="dot", width=2)))
                fig_t.update_layout(yaxis=dict(title="°C"), yaxis2=dict(title="%", overlaying="y", side="right", showgrid=False, automargin=True), hovermode="x unified")
                _style_plotly_fig(fig_t, title="Temperature (±RMSE Band) & Humidity", height=365, right_margin=46)
                _render_chart(fig_t)
            with c2:
                fig_a = go.Figure()
                if "aqi_upper" in df_traj.columns and "aqi_lower" in df_traj.columns:
                    fig_a.add_trace(go.Scatter(x=df_traj["hour_offset"], y=df_traj["aqi_upper"], mode="lines", line=dict(width=0), showlegend=False))
                    fig_a.add_trace(go.Scatter(x=df_traj["hour_offset"], y=df_traj["aqi_lower"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(234,179,8,0.16)", name="AQI ±1 RMSE"))
                fig_a.add_trace(go.Scatter(x=df_traj["hour_offset"], y=df_traj["aqi"], mode="lines+markers", name="US AQI", line=dict(color="#EAB308", width=2.5), marker=dict(size=5)))
                fig_a.update_layout(yaxis=dict(title="US AQI"), hovermode="x unified")
                _style_plotly_fig(fig_a, title="Air Quality Index (±RMSE Band)", height=365)
                _render_chart(fig_a)
            c3, c4 = st.columns(2, gap="medium")
            with c3:
                fig_w = px.bar(df_traj, x="hour_offset", y="wind_speed", color_discrete_sequence=["#4CC9B0"])
                fig_w.update_layout(xaxis_title="Forecast Horizon", yaxis_title="m/s")
                _style_plotly_fig(fig_w, title="Wind Speed (m/s)", height=355, bottom_margin=48)
                _render_chart(fig_w)
            with c4:
                fig_uv = px.line(df_traj, x="hour_offset", y="uv_index", markers=True, color_discrete_sequence=["#F45B69"])
                fig_uv.update_traces(line=dict(width=2.5), marker=dict(size=5))
                fig_uv.update_layout(xaxis_title="Forecast Horizon", yaxis_title="UV Index", hovermode="x unified")
                _style_plotly_fig(fig_uv, title="Solar UV Index (NY Local Daylight)", height=355, bottom_margin=48)
                _render_chart(fig_uv)

        with st.expander("Weather Copilot — Ask About Forecasts, SHAP Drivers & Telemetry", expanded=False):
            st.caption("Bounded LangChain tool-calling assistant grounded in live forecasts, local SHAP attributions, tournament metrics, and SQLite views.")
            chat_hist = st.session_state.setdefault("copilot_history", [])
            qc1, qc2, qc3 = st.columns(3)
            preset_q = None
            if qc1.button("Why today's temperature forecast?", width="stretch"):
                preset_q = "Why did the model predict today's New York temperature based on SHAP?"
            if qc2.button("Compare champion models", width="stretch"):
                preset_q = "Compare champion model RMSE vs 24h Naive baseline across all 6 metrics."
            if qc3.button("48h telemetry & drift summary", width="stretch"):
                preset_q = "Summarize New York weather over the last 48 hours and current drift status."

            with st.form("copilot_query_form", clear_on_submit=True):
                user_q = st.text_input("Ask a question about New York weather, SHAP drivers, models, or drift:", placeholder="e.g., What drives AQI forecasts right now?")
                submitted = st.form_submit_button("Ask AgentWeather Copilot", type="primary", width="stretch")

            raw_q = preset_q or (user_q.strip() if submitted and user_q.strip() else None)
            active_q = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", str(raw_q or ""))).replace("<", "&lt;").replace(">", "&gt;").strip()[:400] if raw_q else None
            if active_q:
                allowed, msg = _allow_action("copilot_chat", cooldown_sec=6, max_per_session=12)
                if not allowed:
                    st.warning(msg)
                else:
                    reply = ask_agentweather_copilot(active_q, state=state, chat_history=chat_hist)
                    chat_hist.append({"role": "user", "content": active_q})
                    chat_hist.append({
                        "role": "assistant",
                        "content": reply["answer"],
                        "tools": reply.get("tools_used", []),
                        "latency": reply.get("latency_sec", 0.0),
                    })
                    st.session_state["copilot_history"] = chat_hist[-8:]
                    st.rerun()

            for msg_item in reversed(chat_hist[-6:]):
                safe_content = str(msg_item.get("content", "")).replace("<", "&lt;").replace(">", "&gt;")
                if msg_item["role"] == "user":
                    st.markdown(f"**You:** {safe_content}")
                else:
                    tools_tag = f" *(Tools: `{', '.join(msg_item['tools'])}` · {msg_item.get('latency', 0)}s)*" if msg_item.get("tools") else ""
                    st.info(f"**Copilot:**{tools_tag}\n\n{safe_content}")
    except Exception as e:
        st.warning(f"Forecast display encountered a recoverable error: {sanitize_error(e)}")

with tab_models:
    st.subheader("4-Family Model Tournament vs. 24h Naive Baseline")
    st.caption("One Model Per Metric  |  Chronological Split: 70% Train / 15% Validation / 15% Test  |  T+24h Exact Targets (Imputed Targets Excluded)  |  Statistical, Classical ML, Deep Learning, Ensemble")
    report_file = os.path.join(CACHE_DIR, "training_report.joblib")
    if os.path.exists(report_file):
        try:
            report = _load_training_report(report_file, os.path.getmtime(report_file))
            rows = []
            for m, d in report.items():
                c_s = d["champion_scores"]
                n_s = d["naive_baseline_scores"]
                t_s = d.get("test_scores", {})
                p_val = d.get("test_p_value")
                p_str = (
                    ("p < 1e-4 (Sig.)" if p_val < 1e-4 else (f"p={p_val:.4f} (Sig.)" if p_val < 0.05 else f"p={p_val:.3f}"))
                    if p_val is not None else "-"
                )
                c68, c95 = d.get("cal_68_pct"), d.get("cal_95_pct")
                o_ratio = d.get("overfit_ratio")
                ts_cv = d.get("ts_cv_rmse")
                ts_std = d.get("ts_cv_std")
                rows.append({
                    "Metric": m.upper(),
                    "Champion Model": d["champion_model"],
                    "Val RMSE (Champ / Naive)": f"{c_s['rmse']} / {n_s['rmse']}",
                    "Val MAE (Champ / Naive)": f"{c_s['mae']} / {n_s['mae']}",
                    "Val R² / Adj R²": f"{c_s['r2']} / {c_s.get('adj_r2', '-')}",
                    "Test RMSE / R²": f"{t_s.get('rmse', '-')} / {t_s.get('r2', '-')}",
                    "Fit Ratio (Val/Tr)": f"{o_ratio}x" if o_ratio is not None else "-",
                    "TS-CV RMSE": f"{ts_cv} ± {ts_std}" if ts_cv is not None and ts_std is not None else "-",
                    "Improvement": f"+{d['improvement_pct']}%",
                    "Test Significance": p_str,
                    "PI Cov (68%/95%)": f"{c68}% / {c95}%" if c68 is not None and c95 is not None else "-",
                    "Excluded Imputed": d.get("excluded_imputed_targets", 0),
                    "Registry": "Updated" if d.get("replaced_registry") else "Retained",
                })
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

            sel_m = st.selectbox("Inspect 4-Family Model Breakdown & Horizon Progression for Metric:", list(report.keys()))
            if sel_m and "all_families" in report[sel_m]:
                fam_map = dict(report[sel_m]["all_families"])
                fam_map["24h Naive Persistence Baseline"] = report[sel_m]["naive_baseline_scores"]
                fam_df = pd.DataFrame(fam_map).T.reset_index().rename(columns={
                    "index": "Model Family",
                    "rmse": "Validation RMSE",
                    "mae": "Validation MAE",
                    "r2": "Validation R²",
                    "adj_r2": "Adjusted R²",
                })
                ordered_cols = [c for c in ["Model Family", "Validation RMSE", "Validation MAE", "Validation R²", "Adjusted R²"] if c in fam_df.columns]
                st.dataframe(fam_df[ordered_cols], width="stretch", hide_index=True)

            anchor_file = os.path.join(CACHE_DIR, "models", "horizon_anchors.joblib")
            if sel_m and os.path.exists(anchor_file):
                anchors = _load_training_report(anchor_file, os.path.getmtime(anchor_file))
                m_anchors = anchors.get(sel_m, {})
                h_rows = []
                for h_step in sorted(m_anchors.keys()):
                    b = m_anchors[h_step]
                    n_tr = b.get("naive_test_rmse", 0.0)
                    t_r = b.get("test_rmse", 0.0)
                    gain = round(((n_tr - t_r) / n_tr) * 100.0, 1) if n_tr and n_tr > 0 else 0.0
                    h_rows.append({
                        "Horizon": f"+{h_step}h",
                        "Model": "Causal RidgeCV Anchor",
                        "Val RMSE": b.get("val_rmse", "-"),
                        "Test RMSE": t_r if t_r else "-",
                        "Naive Test RMSE": n_tr if n_tr else "-",
                        "Test R²": b.get("test_r2", "-"),
                        "Test Gain vs Naive": f"{gain:+.1f}%" if n_tr else "-",
                    })
                d_sel = report.get(sel_m, {})
                t_sel = d_sel.get("test_scores", {})
                nt_sel = d_sel.get("naive_test_scores", {})
                h_rows.append({
                    "Horizon": "+24h",
                    "Model": f"Champion ({d_sel.get('champion_model', '-')})",
                    "Val RMSE": d_sel.get("champion_scores", {}).get("rmse", "-"),
                    "Test RMSE": t_sel.get("rmse", "-"),
                    "Naive Test RMSE": nt_sel.get("rmse", "-"),
                    "Test R²": t_sel.get("r2", "-"),
                    "Test Gain vs Naive": f"+{d_sel.get('improvement_pct', 0.0)}% (Val)",
                })
                if len(h_rows) > 1:
                    st.markdown(f"**Multi-Horizon Forecast Error Progression ({sel_m.upper()}: +1h to +24h)**")
                    st.dataframe(pd.DataFrame(h_rows), width="stretch", hide_index=True)
        except Exception as e:
            st.error(f"Could not load model benchmarks: {sanitize_error(e)}")
    else:
        st.info("Run `python training_pipeline.py` to generate benchmarks.")

with tab_xai:
    st.subheader("Exploratory Data Analysis & SHAP Explainability (2-Year Dataset)")
    try:
        df_eda = _load_eda_dataset()

        st.markdown("**1. Five-Number Summary, IQR & Skewness (All 6 Metrics)**")
        st.dataframe(compute_summary_statistics(df_eda), width="stretch")

        st.markdown("**2. Feature Correlation Matrix (Linear vs Rank)**")
        corr_choice = st.radio("Correlation Method:", ["Pearson (Linear)", "Spearman (Rank / Skew-Robust)"], horizontal=True, label_visibility="collapsed", key="corr_method")
        corr_mode = "spearman" if "Spearman" in corr_choice else "pearson"
        fig_corr = px.imshow(
            compute_correlation_matrix(df_eda, method=corr_mode),
            text_auto=True,
            color_continuous_scale=[[0.0, "#4CC9B0"], [0.5, "#16202C"], [1.0, "#F2994A"]],
            aspect="auto",
        )
        _style_plotly_fig(fig_corr, title=f"{corr_mode.title()} Correlation Matrix", height=440, bottom_margin=56)
        _render_chart(fig_corr)
        st.caption("Correlation quantifies association (linear Pearson or monotonic Spearman), not causation.")

        st.divider()
        dist_m = st.selectbox("3. Inspect Full 2-Year Historical Distribution & Seasonal Spread:", ["temperature", "humidity", "aqi", "uv_index", "wind_speed", "precipitation"], key="eda_d")
        d_left, d_right = st.columns(2, gap="medium")
        with d_left:
            fig_hist = px.histogram(df_eda, x=dist_m, nbins=40, color_discrete_sequence=["#4CC9B0"])
            _style_plotly_fig(fig_hist, title=f"2-Year Distribution: {dist_m.upper()}", height=380, bottom_margin=52)
            _render_chart(fig_hist)
        with d_right:
            box_df = get_monthly_boxplot_frame(df_eda, dist_m)
            if not box_df.empty:
                fig_box = px.box(
                    box_df,
                    x="Month",
                    y=dist_m,
                    category_orders={"Month": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]},
                    color_discrete_sequence=["#7AA2F7"],
                )
                _style_plotly_fig(fig_box, title=f"Monthly Seasonal Boxplot: {dist_m.upper()}", height=380, bottom_margin=52)
                _render_chart(fig_box)

        st.divider()
        shap_m = st.selectbox("4. SHAP Model Explanation Metric:", ["temperature", "humidity", "aqi", "uv_index", "wind_speed", "precipitation"], key="shap_m")
        try:
            shap_bundle = _load_shap_bundle(shap_m)
        except Exception as shap_err:
            shap_bundle = None
            st.warning(f"SHAP visualization paused for {shap_m.upper()}: {sanitize_error(shap_err)}")
        if shap_bundle:
            g_shap = shap_bundle["global_df"]
            wf = shap_bundle["waterfall"]
            bee_df = shap_bundle["beeswarm_df"]
            bee_order = shap_bundle["beeswarm_order"]
            dep_feat = shap_bundle["dependence_feature"]
            dep_df = shap_bundle["dependence_df"]

            s1, s2 = st.columns(2, gap="medium")
            with s1:
                if not g_shap.empty:
                    g_plot = g_shap.head(8).iloc[::-1].copy()
                    g_plot["Short Feature"] = g_plot["Feature"].map(_short_feat_label)
                    fig_g = px.bar(
                        g_plot,
                        x="Mean |SHAP Value|",
                        y="Short Feature",
                        orientation="h",
                        hover_data={"Feature": True, "Short Feature": False, "Mean |SHAP Value|": True},
                        color="Mean |SHAP Value|",
                        color_continuous_scale=[[0.0, "#234952"], [0.5, "#3E9B8F"], [1.0, "#4CC9B0"]],
                    )
                    fig_g.update_yaxes(title="")
                    _style_plotly_fig(fig_g, title=f"Global SHAP Importance ({shap_m.upper()})", height=420, bottom_margin=84)
                    _render_chart(fig_g)
            with s2:
                wf_steps = wf["steps"]
                wf_labels = ["Baseline"] + [_short_feat_label(st_s["label"]) for st_s in wf_steps] + ["Forecast"]
                wf_hover = ["E[f(x)] Baseline"] + [st_s["label"] for st_s in wf_steps] + ["f(x) Forecast"]
                wf_measures = ["absolute"] + ["relative"] * len(wf_steps) + ["total"]
                wf_values = [wf["base_value"]] + [st_s["contribution"] for st_s in wf_steps] + [wf["prediction"]]
                cum_val = wf["base_value"]
                path_vals = [cum_val]
                for st_s in wf_steps:
                    cum_val += st_s["contribution"]
                    path_vals.append(cum_val)
                path_vals.append(wf["prediction"])
                y_min, y_max = min(path_vals), max(path_vals)
                y_pad = max(0.5, (y_max - y_min) * 0.28)
                fig_wf = go.Figure(go.Waterfall(
                    orientation="v",
                    measure=wf_measures,
                    x=wf_labels,
                    y=wf_values,
                    hovertext=wf_hover,
                    text=[f"{v:+.2f}" if m == "relative" else f"{v:.2f}" for v, m in zip(wf_values, wf_measures)],
                    textposition="outside",
                    increasing=dict(marker=dict(color="#F45B69")),
                    decreasing=dict(marker=dict(color="#4CC9B0")),
                    totals=dict(marker=dict(color="#7AA2F7")),
                ))
                fig_wf.update_layout(
                    xaxis=dict(tickangle=-30, automargin=True),
                    yaxis=dict(range=[y_min - y_pad, y_max + y_pad], automargin=True),
                )
                _style_plotly_fig(
                    fig_wf,
                    title=f"SHAP Waterfall ({shap_m.upper()}): {wf['base_value']:.1f} to {wf['prediction']:.1f}",
                    height=420,
                    show_legend=False,
                    bottom_margin=84,
                    left_margin=58,
                )
                _render_chart(fig_wf)

            s3, s4 = st.columns(2, gap="medium")
            with s3:
                if not bee_df.empty:
                    short_bee_order = [_short_feat_label(f) for f in bee_order]
                    fig_bee = px.scatter(
                        bee_df,
                        x="SHAP Value",
                        y="Y Pos",
                        color="Normalized Feature Value",
                        color_continuous_scale=[[0.0, "#4CC9B0"], [0.5, "#64748B"], [1.0, "#F45B69"]],
                        hover_data={"Feature": True, "Raw Value": True, "SHAP Value": True, "Y Pos": False, "Normalized Feature Value": False},
                    )
                    fig_bee.add_vline(x=0, line_dash="dash", line_color="rgba(237,242,247,0.35)")
                    fig_bee.update_yaxes(tickmode="array", tickvals=list(range(len(short_bee_order))), ticktext=short_bee_order, title="", automargin=True)
                    fig_bee.update_traces(marker=dict(size=6, opacity=0.80))
                    _style_plotly_fig(fig_bee, title=f"SHAP Beeswarm ({shap_m.upper()})", height=410, bottom_margin=56)
                    _render_chart(fig_bee)
            with s4:
                if not dep_df.empty:
                    fig_dep = px.scatter(
                        dep_df,
                        x="Feature Value",
                        y="SHAP Impact",
                        color="SHAP Impact",
                        color_continuous_scale=[[0.0, "#4CC9B0"], [0.5, "#64748B"], [1.0, "#F45B69"]],
                    )
                    fig_dep.add_hline(y=0, line_dash="dash", line_color="rgba(237,242,247,0.35)")
                    _style_plotly_fig(fig_dep, title=f"SHAP Dependence: {_short_feat_label(dep_feat)} ({shap_m.upper()})", height=410, bottom_margin=56)
                    _render_chart(fig_dep)

        _METRIC_COLORS = {
            "temperature": "#F2994A",
            "humidity": "#7AA2F7",
            "aqi": "#EAB308",
            "uv_index": "#F45B69",
            "wind_speed": "#4CC9B0",
            "precipitation": "#5B9BD5",
        }
        _METRIC_LABELS = {
            "temperature": "Temp (°C)",
            "humidity": "Humidity (%)",
            "aqi": "US AQI",
            "uv_index": "UV Index",
            "wind_speed": "Wind (m/s)",
            "precipitation": "Precip (mm)",
        }

        def _plot_6metric_grid(df_grid: pd.DataFrame, x_title: str, chart_title: str) -> go.Figure:
            cols = [c for c in ("temperature", "humidity", "aqi", "uv_index", "wind_speed", "precipitation") if c in df_grid.columns]
            fig = make_subplots(
                rows=3,
                cols=2,
                subplot_titles=[_METRIC_LABELS.get(c, c) for c in cols],
                horizontal_spacing=0.10,
                vertical_spacing=0.14,
            )
            for idx, col in enumerate(cols):
                r, c = (idx // 2) + 1, (idx % 2) + 1
                fig.add_trace(
                    go.Scatter(
                        x=df_grid.index,
                        y=df_grid[col],
                        mode="lines+markers",
                        name=_METRIC_LABELS.get(col, col),
                        line=dict(color=_METRIC_COLORS.get(col, "#4CC9B0"), width=2.2),
                        marker=dict(size=4),
                        showlegend=False,
                    ),
                    row=r,
                    col=c,
                )
            fig.update_xaxes(title_text=x_title, row=3, gridcolor="rgba(148, 163, 184, 0.10)", automargin=True)
            fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.10)", automargin=True)
            _style_plotly_fig(fig, title=chart_title, height=620, bottom_margin=48, left_margin=46, right_margin=24)
            return fig

        st.divider()
        st.markdown("**5a. NY-Local Diurnal Profiles (All 6 Metrics, Native Units)**")
        _render_chart(_plot_6metric_grid(compute_diurnal_profiles(df_eda), "NY Hour (0-23)", "NY Diurnal Cycle Across 6 Metrics"))

        st.markdown("**5b. 12-Month Seasonal Profiles (New York, Native Units)**")
        _render_chart(_plot_6metric_grid(compute_monthly_seasonality(df_eda), "Month (1-12)", "12-Month Seasonality Across 6 Metrics"))

        st.markdown("**5c. Temporal Autocorrelation (ACF) Across Forecast Lags**")
        acf_df = compute_autocorrelation_profile(df_eda)
        acf_melt = acf_df.melt(id_vars="Lag", var_name="Metric", value_name="Autocorrelation")
        fig_acf = px.bar(acf_melt, x="Lag", y="Autocorrelation", color="Metric", barmode="group", color_discrete_map=_METRIC_COLORS)
        _style_plotly_fig(fig_acf, title="Autocorrelation (ACF) at 1h..48h Lags", height=380, bottom_margin=64)
        _render_chart(fig_acf)
        st.dataframe(acf_df, width="stretch", hide_index=True)

        st.markdown("**5d. Seasonal & Diurnal Hypothesis Tests (One-Way ANOVA F & Kruskal-Wallis H)**")
        st.dataframe(compute_variance_tests(df_eda), width="stretch", hide_index=True)

        with st.expander("Read-Only Historical SQLite Views Explorer (`weather_history_view` & `monthly_weather_summary`)"):
            preset_label = st.selectbox(
                "Preset Analytical SQL Query:",
                list(SQL_PRESET_QUERIES.keys()),
                key="sql_preset_choice",
            )
            sql_input = st.text_area(
                "SQL Query (Read-only SELECT / WITH over 2-year NY hourly views):",
                value=SQL_PRESET_QUERIES[preset_label],
                height=88,
                key="sql_query_editor",
            )
            try:
                sql_df = run_readonly_sql_analytics(df_eda, sql_input)
                st.dataframe(sql_df, width="stretch", hide_index=True)
            except ValueError as sql_err:
                st.warning(f"Blocked non-SELECT query: {sql_err}")

        st.divider()
        st.markdown("**6. Data Alignment & Tiered Imputation Peak Validation**")
        val_imp = _load_imputation_validation(df_eda)
        imputed_rows = int(df_eda["is_imputed"].sum()) if "is_imputed" in df_eda.columns else 0
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Hourly Aligned Rows", f"{len(df_eda):,}", delta=f"{imputed_rows} imputed (excluded)", delta_color="off")
        q2.metric("1–3h AQI Log-Scale RMSE", f"{val_imp['short_aqi_log_rmse']}", delta=f"Linear baseline: {val_imp['short_aqi_linear_rmse']}", delta_color="off")
        q3.metric("4–24h Yesterday RMSE", f"{val_imp['medium_aqi_rmse']}", delta=f"MAE: {val_imp['medium_aqi_mae']}", delta_color="off")
        q4.metric("High-AQI (>=140) Peak Recall", f"{val_imp['peak_alert_recall_pct']}%", delta=f"Near-alert: {val_imp['peak_near_alert_recall_pct']}% | Bias: {val_imp['peak_mean_bias']}", delta_color="off")
        parity_status = "Verified (Zero Training-Serving Skew)" if state.get("schema_verified", True) else "Schema Mismatch"
        st.caption(
            f"**Feature Store & Lineage:** `Hopsworks agent_weather_features:v5 (HUDI Offline + RonDB Online)` | "
            f"**Training-Serving Parity:** `{parity_status}` ({state.get('feature_count', 30)} shared engineered features)"
        )
    except Exception as e:
        st.warning(f"EDA/SHAP display paused: {sanitize_error(e)}")

def _render_ledger_section(
    title: str,
    log_type: str,
    file_path: str,
    limit: int = 8,
    flatten_predictions: bool = False,
    empty_msg: str = "No records logged yet.",
    alert_prefix: str = "",
) -> list:
    """Renders readable recent audit records (merged local + Hopsworks cloud) with raw JSON preview."""
    st.markdown(f"**{title}**")
    records = read_merged_ledger_records(log_type, file_path, limit=limit)
    if not records:
        if alert_prefix:
            st.success(empty_msg)
        else:
            st.info(empty_msg)
        return []
    if alert_prefix:
        st.error(f"{len(records)} {alert_prefix}")
    ordered = list(reversed(records))
    if flatten_predictions:
        flat = [{"timestamp": r.get("timestamp", ""), "city": r.get("city", ""), **r.get("predictions", {})} for r in ordered]
        df_view = pd.DataFrame(flat)
    else:
        df_view = pd.DataFrame(ordered)
    st.dataframe(df_view, width="stretch", hide_index=True)
    with st.expander(f"Inspect Raw JSON ({os.path.basename(file_path)})"):
        st.json(ordered)
    return records


with tab_obs:
    try:
        st.subheader("Drift Surveillance, Agent Calls & Failure Logs")
        d1, d2, d3 = st.columns(3)
        ks_p = state.get("data_drift_pvalue")
        ks_p_str = ("p < 1e-4" if ks_p < 1e-4 else f"p={ks_p:.4f}") if ks_p is not None else "Threshold: < 0.65"
        worst_d = str(state.get("worst_drift_metric", "")).upper()
        d1_delta = f"Worst: {worst_d} ({ks_p_str}) | Limit < 0.65" if worst_d else "Threshold: < 0.65"
        d1.metric("Data Drift (KS vs 30d)", f"{state.get('data_drift_score', 0.0):.3f}", delta=d1_delta, delta_color="off")
        d2.metric("Model Error Drift (Rolling 24h)", f"{state.get('model_drift_score', 0.0):.3f}", delta="Threshold: < 1.50", delta_color="off")
        d3.metric(
            "Retrain Status",
            "TRIGGERED" if state.get("drift_detected") else "HEALTHY",
            delta="Retrain Scheduled" if state.get("drift_detected") else "Within Bounds",
            delta_color="inverse" if state.get("drift_detected") else "off",
        )
        if state.get("team_drift_alert"):
            st.error(f"**Team Alert Dispatched:** {state['team_drift_alert']}")
        if state.get("drift_breakdown"):
            st.markdown("**5-Metric KS Statistical Surveillance (7d Live vs 30d Baseline)**")
            st.dataframe(pd.DataFrame(state["drift_breakdown"]), width="stretch", hide_index=True)

        if "sim_feedback" in st.session_state:
            st.info(st.session_state.pop("sim_feedback"))

        with st.expander("Verification & Failure Simulation Lab (Alerts, Drift & LLM Fallback)"):
            st.caption(
                "Controlled triggers to verify fail-safe fallbacks and logging without altering production schedules or API keys."
            )
            b1, b2, b3, b4 = st.columns(4)
            if b1.button("Simulate Hazard Alerts", width="stretch"):
                allowed, msg = _allow_action("sim_lab", cooldown_sec=10, max_per_session=12)
                if not allowed:
                    st.session_state["sim_feedback"] = f"Rate limit: {msg}"
                else:
                    extreme = {
                        "aqi": 215.0, "temperature": 38.5, "precipitation": 14.0,
                        "rain_probability": 90.0, "humidity": 88.0, "uv_index": 9.5,
                        "wind_speed": 16.5, "wind_deg": 240.0,
                    }
                    sim_state = dict(state)
                    sim_state["forecast"] = extreme
                    sim_state["alerts"] = _rule_based_alerts(extreme, attach_shap=True)
                    sim_state["skip_llm"] = True
                    sim_state = _apply_agent_delta(sim_state, run_weather_report_agent(sim_state))
                    sim_state["skip_llm"] = False
                    st.session_state["agent_state"] = sim_state
                    st.session_state["sim_feedback"] = f"Triggered {len(sim_state['alerts'])} simulated hazard alerts (zero LLM spend). Open 'Forecast & Briefings' tab to inspect."
                st.rerun()

            if b2.button("Inject Drift Error", width="stretch"):
                allowed, msg = _allow_action("sim_lab", cooldown_sec=10, max_per_session=12)
                if not allowed:
                    st.session_state["sim_feedback"] = f"Rate limit: {msg}"
                else:
                    sim_state = dict(state)
                    sim_state["simulate_drift_spike"] = True
                    sim_state = _apply_agent_delta(sim_state, run_drift_agent(sim_state))
                    sim_state["simulate_drift_spike"] = False
                    st.session_state["agent_state"] = sim_state
                    st.session_state["sim_feedback"] = (
                        f"Drift error injected (+15°C shift): KS={sim_state.get('data_drift_score'):.3f}, "
                        f"Model Error={sim_state.get('model_drift_score'):.3f}, Retrain=TRIGGERED. Inspect Drift Log below."
                    )
                st.rerun()

            if b3.button("Simulate LLM Failure", width="stretch"):
                allowed, msg = _allow_action("sim_lab", cooldown_sec=10, max_per_session=12)
                if not allowed:
                    st.session_state["sim_feedback"] = f"Rate limit: {msg}"
                else:
                    sim_state = dict(state)
                    sim_state["simulate_llm_failure"] = True
                    sim_state = _apply_agent_delta(sim_state, run_weather_report_agent(sim_state))
                    sim_state["simulate_llm_failure"] = False
                    st.session_state["agent_state"] = sim_state
                    st.session_state["sim_feedback"] = "Simulated Groq API outage: deterministic fallback executed with zero downtime and logged in Failed Agent Calls."
                st.rerun()

            if b4.button("Restore Live State", width="stretch"):
                allowed, msg = _allow_action("live_refresh", cooldown_sec=15, max_per_session=15)
                if not allowed:
                    st.session_state["sim_feedback"] = f"Rate limit: {msg}"
                else:
                    _get_shared_agent_state.clear()
                    st.session_state["agent_state"] = dict(_get_shared_agent_state(TARGET_CITY))
                    st.session_state["sim_feedback"] = "Restored clean live New York pipeline state."
                st.rerun()

        o1, o2 = st.columns(2)
        with o1:
            _render_ledger_section("Drift Log (`drift_log.jsonl` + Cloud)", "drift_log", DRIFT_LOG_FILE, limit=8)
            _render_ledger_section("Forecast Ledger (`forecast_ledger.jsonl` + Cloud)", "forecast_ledger", FORECAST_LEDGER_FILE, limit=6, flatten_predictions=True)
        with o2:
            _render_ledger_section("Agent Call Log (`agent_calls.jsonl` + Cloud)", "agent_call_log", AGENT_CALL_LOG_FILE, limit=8)
            _render_ledger_section(
                "Failed Agent Calls (`failure_log.jsonl` + Cloud)",
                "failure_log",
                FAILURE_LOG_FILE,
                limit=8,
                empty_msg="Zero failed agent calls recorded (use Verification Lab above to test fallback).",
                alert_prefix="failed call(s) logged (Fallback handled safely).",
            )
    except Exception as e:
        st.warning(f"Observability tab encountered a recoverable error: {sanitize_error(e)}")
