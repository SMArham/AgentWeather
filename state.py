"""
State definition for AgentWeather LangGraph multi-agent system.
Uses Annotated list reducer for race-free parallel fan-out / fan-in logging.
"""
import operator
from typing import TypedDict, List, Dict, Any, Annotated


class AgentWeatherState(TypedDict, total=False):
    city: str
    timestamp: str
    features: Dict[str, float]
    schema_verified: bool
    feature_count: int
    serving_source: str
    forecast: Dict[str, float]
    forecast_uncertainty: Dict[str, float]
    forecast_trajectory: List[Dict[str, Any]]  # Hourly 24-hour future trajectory
    alerts: List[Dict[str, Any]]
    alert_summary: str
    weather_report: str
    weather_report_skipped: bool
    report_quality_score: int
    data_drift_score: float
    data_drift_pvalue: float
    worst_drift_metric: str
    drift_breakdown: List[Dict[str, Any]]
    model_drift_score: float
    drift_detected: bool
    team_drift_alert: str
    force_report: bool
    simulate_llm_failure: bool
    simulate_drift_spike: bool
    skip_llm: bool
    agent_logs: Annotated[List[Dict[str, Any]], operator.add]
