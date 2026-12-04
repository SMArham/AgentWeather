"""
State definition for AgentWeather LangGraph multi-agent system.
"""
from typing import TypedDict, List, Dict, Any, Optional


class AgentWeatherState(TypedDict, total=False):
    city: str
    timestamp: str
    features: Dict[str, float]
    forecast: Dict[str, float]
    forecast_uncertainty: Dict[str, float]
    forecast_trajectory: List[Dict[str, Any]]  # Hourly 24-hour future trajectory
    alerts: List[Dict[str, Any]]
    alert_summary: str
    weather_report: str
    weather_report_skipped: bool
    data_drift_score: float
    model_drift_score: float
    drift_detected: bool
    team_drift_alert: str
    force_report: bool
    simulate_llm_failure: bool
    simulate_drift_spike: bool
    skip_llm: bool
    agent_logs: List[Dict[str, Any]]
