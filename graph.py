"""
Unified LangGraph Multi-Agent Workflow for AgentWeather.
Connects Forecast -> Alert -> Weather Report -> Drift in one StateGraph
with shared state persisted to the Forecast Ledger.
"""
from langgraph.graph import StateGraph, END
from state import AgentWeatherState
from forecast_agent import run_forecast_agent
from alert_agent import run_alert_agent
from weather_report_agent import run_weather_report_agent
from drift_agent import run_drift_agent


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


def run_agentweather_graph(city: str = "New York") -> AgentWeatherState:
    """Executes the compiled LangGraph multi-agent pipeline."""
    app_graph = build_agentweather_graph()
    result = app_graph.invoke(AgentWeatherState(city=city, agent_logs=[]))
    return result


if __name__ == "__main__":
    out = run_agentweather_graph("New York")
    print("\n" + out.get("weather_report", ""))
    print(f"\n[Graph Complete] Drift Detected: {out.get('drift_detected')} | Alerts: {len(out.get('alerts', []))}")
