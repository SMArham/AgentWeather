"""
Unified LangGraph Multi-Agent Workflow for AgentWeather.
Connects Forecast -> Alert -> Weather Report -> Drift in one StateGraph
with shared state persisted in the Forecast Ledger between runs.
Supports automatic retraining trigger when drift crosses threshold.
"""
import sys
from langgraph.graph import StateGraph, END
from state import AgentWeatherState
from forecast_agent import run_forecast_agent
from alert_agent import run_alert_agent
from weather_report_agent import run_weather_report_agent
from drift_agent import run_drift_agent
from utils import read_ledger_records, read_merged_ledger_records, flush_hopsworks_logs, FORECAST_LEDGER_FILE, DRIFT_LOG_FILE


def build_agentweather_graph():
    """Compiles the 4-node LangGraph StateGraph."""
    workflow = StateGraph(AgentWeatherState)
    workflow.add_node("forecast_agent", run_forecast_agent)
    workflow.add_node("alert_agent", run_alert_agent)
    workflow.add_node("weather_report_agent", run_weather_report_agent)
    workflow.add_node("drift_agent", run_drift_agent)

    workflow.set_entry_point("forecast_agent")
    workflow.add_edge("forecast_agent", "alert_agent")
    workflow.add_edge("alert_agent", "weather_report_agent")
    workflow.add_edge("weather_report_agent", "drift_agent")
    workflow.add_edge("drift_agent", END)

    return workflow.compile()


def run_agentweather_graph(city: str = "New York", retrain_on_drift: bool = False) -> AgentWeatherState:
    """
    Executes the compiled LangGraph multi-agent pipeline, loading prior ledger state
    and optionally dispatching retraining if drift crosses threshold outside cooldown.
    """
    prior_ledgers = read_merged_ledger_records("forecast_ledger", FORECAST_LEDGER_FILE, limit=1)
    prior_features = prior_ledgers[-1].get("predictions", {}) if prior_ledgers else {}

    app_graph = build_agentweather_graph()
    result = app_graph.invoke(AgentWeatherState(city=city, features=prior_features, agent_logs=[]))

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
    out = run_agentweather_graph("New York", retrain_on_drift=retrain_flag)
    flush_hopsworks_logs(timeout=10.0)
    print("\n" + out.get("weather_report", ""))
    print(f"\n[Graph Complete] Drift Detected: {out.get('drift_detected')} | Alerts: {len(out.get('alerts', []))}")
