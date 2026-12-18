"""
Alert Agent: Evaluates fixed environmental hazard rules across ALL SIX metrics
(AQI, Temperature, Precipitation, Humidity, UV Index, Wind Speed)
for General Public, Sensitive Groups, and Outdoor Workers, grounded with SHAP drivers.
Surfaces Groq LLM public-safety synthesis in AgentWeatherState with deterministic fallback.
"""
import importlib
import time
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from state import AgentWeatherState
from explainability import get_top_shap_drivers
import utils as _utils
from utils import log_agent_call, get_pkt_now, get_secret, sanitize_error


class AlertSummarySchema(BaseModel):
    """Structured public-safety advisory generated when environmental hazard thresholds fire."""

    public_safety_summary: str = Field(description="2 crisp public-safety sentences naming hazardous metrics and key SHAP drivers")
    priority_action: str = Field(description="1 immediate action for affected groups")


_ALERT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a meteorological safety officer for {city}. Summarize hazard alerts accurately without HTML."),
    ("human", "Summarize these {count} hazard alerts and their SHAP drivers concisely: {alerts}"),
])

_METRIC_KEY_MAP = {
    "AQI": "aqi",
    "Temperature": "temperature",
    "Precipitation": "precipitation",
    "Humidity": "humidity",
    "UV Index": "uv_index",
    "Wind Speed": "wind_speed",
}


def _rule_based_alerts(forecast: dict, attach_shap: bool = False) -> list:
    alerts = []

    # 1. Air Quality Index (AQI)
    aqi = forecast.get("aqi", 0.0)
    if aqi >= 200:
        alerts.append({
            "metric": "AQI", "level": "Hazardous", "target_group": "Sensitive Groups",
            "message": f"Critical AQI spike ({aqi:.0f}). Severe respiratory risk.",
            "recommendation": "Stay indoors, use HEPA filtration, wear N95 masks outdoors."
        })
        alerts.append({
            "metric": "AQI", "level": "Hazardous", "target_group": "Outdoor Workers",
            "message": f"Dangerous particulate levels ({aqi:.0f} AQI).",
            "recommendation": "Mandate N95 PPE and hourly indoor rotation breaks."
        })
    elif aqi >= 140:
        alerts.append({
            "metric": "AQI", "level": "Unhealthy for Sensitive Groups", "target_group": "Sensitive Groups",
            "message": f"Elevated particulate pollution ({aqi:.0f} AQI).",
            "recommendation": "Limit prolonged outdoor exertion and keep asthma medication handy."
        })

    # 2. Temperature (Heat & Freeze)
    temp = forecast.get("temperature", 20.0)
    if temp >= 36.0:
        alerts.append({
            "metric": "Temperature", "level": "Extreme Heat Advisory", "target_group": "Outdoor Workers",
            "message": f"High ambient heat predicted ({temp:.1f}°C). Heat exhaustion risk.",
            "recommendation": "Enforce shaded hydration breaks every 30 mins."
        })
    elif temp <= 2.0:
        alerts.append({
            "metric": "Temperature", "level": "Freeze / Cold Advisory", "target_group": "General Public",
            "message": f"Near/sub-freezing temperatures expected ({temp:.1f}°C).",
            "recommendation": "Wear layered thermal clothing and watch for icy pavements."
        })

    # 3. Precipitation & Rain Probability
    precip = forecast.get("precipitation", 0.0)
    rain_prob = forecast.get("rain_probability", 0.0)
    if precip >= 5.0 or rain_prob >= 70.0:
        alerts.append({
            "metric": "Precipitation", "level": "Heavy Rain / Wet Commute", "target_group": "General Public",
            "message": f"Significant rainfall expected ({precip:.1f} mm, {rain_prob:.0f}% probability).",
            "recommendation": "Allow extra commute time and avoid flood-prone underpasses."
        })

    # 4. Relative Humidity
    hum = forecast.get("humidity", 50.0)
    if hum >= 85.0:
        alerts.append({
            "metric": "Humidity", "level": "High Humidity / Muggy", "target_group": "Sensitive Groups",
            "message": f"Very high relative humidity ({hum:.0f}%), increasing heat-index stress.",
            "recommendation": "Stay hydrated and keep indoor spaces ventilated."
        })

    # 5. UV Index
    uv = forecast.get("uv_index", 0.0)
    if uv >= 7.0:
        alerts.append({
            "metric": "UV Index", "level": "High / Very High UV", "target_group": "General Public",
            "message": f"Strong solar UV radiation ({uv:.1f}).",
            "recommendation": "Apply SPF 50+ sunscreen and wear UV-blocking sunglasses."
        })

    # 6. Wind Speed
    wind_spd = forecast.get("wind_speed", 0.0)
    if wind_spd >= 10.0:
        alerts.append({
            "metric": "Wind Speed", "level": "High Wind Advisory", "target_group": "Outdoor Workers",
            "message": f"Strong gusty winds ({wind_spd:.1f} m/s) forecasted.",
            "recommendation": "Secure loose scaffolding/materials and avoid elevated work."
        })

    if attach_shap and alerts:
        driver_cache = {}
        for alert in alerts:
            m_key = _METRIC_KEY_MAP.get(alert["metric"])
            if m_key:
                if m_key not in driver_cache:
                    driver_cache[m_key] = get_top_shap_drivers(m_key, top_k=2)
                drivers = driver_cache[m_key]
                if drivers:
                    alert["drivers"] = ", ".join(f"{d['feature']} ({d['contribution']:+.2f})" for d in drivers)

    return alerts


def run_alert_agent(state: AgentWeatherState) -> AgentWeatherState:
    forecast = state.get("forecast", {})
    city = state.get("city", "New York")
    print(f"[{get_pkt_now().strftime('%H:%M:%S PKT')}] [Alert Agent] Evaluating 6-metric hazard rules for {city}...")

    t0 = time.time()
    alerts = _rule_based_alerts(forecast, attach_shap=True)
    alert_summary = ""

    # Optional Groq LLM enrichment surfaced directly in state with strict fallback & failure logging
    groq_key = get_secret("GROQ_API_KEY")
    if alerts and groq_key and not state.get("skip_llm"):
        prompt_summary = f"AlertSummarySchema synthesis for {len(alerts)} hazards in {city}"
        try:
            if not hasattr(_utils, "get_groq_llm"):
                importlib.reload(_utils)
            llm = _utils.get_groq_llm(temperature=0.2, max_tokens=500, timeout=12)
            chain = _ALERT_PROMPT | llm.with_structured_output(AlertSummarySchema, method="json_schema")
            structured = chain.invoke({"city": city, "count": len(alerts), "alerts": alerts})
            alert_summary = f"{structured.public_safety_summary} Priority Action: {structured.priority_action}".replace("<", "&lt;").replace(">", "&gt;").strip()
            if not alert_summary:
                raise ValueError("Empty LLM alert summary")
            log_agent_call("AlertAgent", prompt_summary, alert_summary, time.time() - t0, status="SUCCESS")
        except Exception as e:
            alert_summary = f"Active Hazards ({len(alerts)}): " + "; ".join(f"{a['metric']} ({a['level']})" for a in alerts)
            log_agent_call("AlertAgent", prompt_summary, "Fallback to deterministic rules", time.time() - t0, status="FAILED_FALLBACK", error=sanitize_error(e))
    else:
        if alerts:
            alert_summary = f"Active Hazards ({len(alerts)}): " + "; ".join(f"{a['metric']} ({a['level']})" for a in alerts)
        log_agent_call("AlertAgent", f"Rule evaluation for {city}", f"Triggered {len(alerts)} alerts (Deterministic Rule Engine)", time.time() - t0, status="SUCCESS")

    return {
        "alerts": alerts,
        "alert_summary": alert_summary,
        "agent_logs": [{
            "agent": "AlertAgent",
            "timestamp_pkt": get_pkt_now().isoformat(),
            "alerts_triggered": len(alerts),
        }],
    }
