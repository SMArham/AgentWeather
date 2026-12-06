"""
Unified LangGraph Multi-Agent Workflow for AgentWeather.
Connects Forecast -> Alert -> [Conditional: Weather Report] -> Drift in one StateGraph
with shared state persisted via Forecast Ledger.
Routes Weather Report Agent on daily schedule or whenever new hazard alerts trigger.
"""
import os
import sys
from typing import Literal
from langgraph.graph import StateGraph, END
from state import AgentWeatherState
from forecast_agent import run_forecast_agent
from alert_agent import run_alert_agent
from weather_report_agent import run_weather_report_agent
from drift_agent import run_drift_agent
from utils import (
    read_ledger_records,
    read_merged_ledger_records,
    flush_hopsworks_logs,
    get_pkt_now,
    CACHE_DIR,
    FORECAST_LEDGER_FILE,
    AGENT_CALL_LOG_FILE,
    DRIFT_LOG_FILE,
)


def _route_after_alert(state: AgentWeatherState) -> Literal["weather_report_agent", "carry_forward_report"]:
    """Runs Weather Report Agent when forced (UI/tests), when hazards fire, or at daily briefing hours."""
    if state.get("force_report", True) or len(state.get("alerts", [])) > 0:
        return "weather_report_agent"
    now_pkt = get_pkt_now()
    if now_pkt.hour in (0, 8, 20):
        return "weather_report_agent"
    recent_calls = read_ledger_records(AGENT_CALL_LOG_FILE, limit=10)
    has_today = any(
        c.get("agent") == "WeatherReportAgent" and str(c.get("timestamp", "")).startswith(now_pkt.strftime("%Y-%m-%d"))
        for c in recent_calls
    )
    return "carry_forward_report" if has_today else "weather_report_agent"


def _carry_forward_report(state: AgentWeatherState) -> dict:
    """Reuses today's full cached WeatherReportAgent briefing when no new alert requires an extra LLM call."""
    cache_rep_md = os.path.join(CACHE_DIR, "latest_weather_report.md")
    latest_rep = ""
    if os.path.exists(cache_rep_md):
        try:
            with open(cache_rep_md, "r", encoding="utf-8") as f:
                candidate = f.read().strip()
            if len(candidate) >= 120:
                latest_rep = candidate
        except Exception:
            pass
    if not latest_rep:
        return run_weather_report_agent(state)
    return {
        "weather_report": latest_rep,
        "weather_report_skipped": True,
        "agent_logs": [{"agent": "WeatherReportAgent", "timestamp_pkt": get_pkt_now().isoformat(), "status": "CARRIED_FORWARD"}],
    }


def build_agentweather_graph():
    """Compiles the hybrid conditional + parallel LangGraph StateGraph (Report & Drift execute concurrently)."""
    workflow = StateGraph(AgentWeatherState)
    workflow.add_node("forecast_agent", run_forecast_agent)
    workflow.add_node("alert_agent", run_alert_agent)
    workflow.add_node("weather_report_agent", run_weather_report_agent)
    workflow.add_node("carry_forward_report", _carry_forward_report)
    workflow.add_node("drift_agent", run_drift_agent)

    workflow.set_entry_point("forecast_agent")
    workflow.add_edge("forecast_agent", "alert_agent")
    workflow.add_conditional_edges(
        "alert_agent",
        _route_after_alert,
        {
            "weather_report_agent": "weather_report_agent",
            "carry_forward_report": "carry_forward_report",
        },
    )
    # Parallel fan-out: Drift surveillance runs concurrently with conditional weather briefing
    workflow.add_edge("alert_agent", "drift_agent")
    workflow.add_edge("weather_report_agent", END)
    workflow.add_edge("carry_forward_report", END)
    workflow.add_edge("drift_agent", END)

    return workflow.compile()


def run_agentweather_graph(
    city: str = "New York",
    retrain_on_drift: bool = False,
    force_report: bool = True,
) -> AgentWeatherState:
    """
    Executes the compiled LangGraph multi-agent pipeline with LangSmith run metadata
    and optional drift-triggered retraining outside the 12h cooldown.
    """
    prior_ledgers = read_merged_ledger_records("forecast_ledger", FORECAST_LEDGER_FILE, limit=1)
    prior_features = prior_ledgers[-1].get("predictions", {}) if prior_ledgers else {}

    app_graph = build_agentweather_graph()
    run_config = {
        "run_name": f"AgentWeather-{city}",
        "tags": ["agentweather", "langgraph", "hourly" if not force_report else "interactive"],
        "metadata": {"city": city, "retrain_on_drift": retrain_on_drift, "force_report": force_report},
    }
    result = app_graph.invoke(
        AgentWeatherState(city=city, features=prior_features, force_report=force_report, agent_logs=[]),
        config=run_config,
    )

    if retrain_on_drift and result.get("drift_detected"):
        recent_drifts = read_ledger_records(DRIFT_LOG_FILE, limit=2)
        last_action = recent_drifts[-1].get("action", "") if recent_drifts else ""
        if "Cooldown Active" not in last_action:
            print("[LangGraph] Drift threshold crossed — triggering automated retraining pipeline...")
            from training_pipeline import run_training_pipeline
            run_training_pipeline(city)

    return result


if __name__ == "__main__":
    retrain_flag = "--retrain-on-drift" in sys.argv
    hourly_mode = "--hourly-schedule" in sys.argv
    out = run_agentweather_graph("New York", retrain_on_drift=retrain_flag, force_report=not hourly_mode)
    flush_hopsworks_logs(timeout=10.0)
    print("\n" + out.get("weather_report", ""))
    print(f"\n[Graph Complete] Drift Detected: {out.get('drift_detected')} | Alerts: {len(out.get('alerts', []))}")
