"""
Alert Agent: Evaluates fixed environmental hazard rules across ALL SIX metrics
(AQI, Temperature, Precipitation, Humidity, UV Index, Wind Speed)
for General Public, Sensitive Groups, and Outdoor Workers.
Supports optional Groq LLM advisory enrichment with deterministic fallback.
"""
import os
import time
from state import AgentWeatherState
from utils import log_agent_call, get_pkt_now, get_secret, sanitize_error


def _rule_based_alerts(forecast: dict) -> list:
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

    return alerts


def run_alert_agent(state: AgentWeatherState) -> AgentWeatherState:
    forecast = state.get("forecast", {})
    city = state.get("city", "New York")
    print(f"[{get_pkt_now().strftime('%H:%M:%S PKT')}] [Alert Agent] Evaluating 6-metric hazard rules for {city}...")

    t0 = time.time()
    alerts = _rule_based_alerts(forecast)

    # Optional Groq LLM enrichment with strict fallback & failure logging
    groq_key = get_secret("GROQ_API_KEY")
    if alerts and groq_key:
        prompt = f"Summarize these {len(alerts)} weather hazard alerts for {city} concisely for public safety: {alerts}"
        try:
            from langchain_groq import ChatGroq
            llm = ChatGroq(model="openai/gpt-oss-120b", api_key=groq_key, temperature=0.2, max_tokens=200, timeout=12, max_retries=2)
            resp = llm.invoke(prompt)
            log_agent_call("AlertAgent", prompt, str(resp.content), time.time() - t0, status="SUCCESS")
        except Exception as e:
            log_agent_call("AlertAgent", prompt, "Fallback to deterministic rules", time.time() - t0, status="FAILED", error=sanitize_error(e))
    else:
        log_agent_call("AlertAgent", f"Rule evaluation for {city}", f"Triggered {len(alerts)} alerts (Deterministic Rule Engine)", time.time() - t0, status="SUCCESS")

    state["alerts"] = alerts
    logs = state.get("agent_logs", [])
    logs.append({
        "agent": "AlertAgent",
        "timestamp_pkt": get_pkt_now().isoformat(),
        "alerts_triggered": len(alerts),
    })
    state["agent_logs"] = logs
    return state
