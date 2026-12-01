"""
Weather Report Agent: Synthesizes 24h forecasts and hazard alerts
into a news-style weather report using Groq LLM with deterministic fallback.
Logs prompt, response, latency, status, and failures.
"""
import os
import time
from state import AgentWeatherState
from utils import log_agent_call, get_pkt_now, get_secret


def _deterministic_report(city: str, forecast: dict, alerts: list) -> str:
    temp = forecast.get("temperature", 15.0)
    aqi = forecast.get("aqi", 50.0)
    hum = forecast.get("humidity", 60.0)
    wind = forecast.get("wind_speed", 4.0)
    wind_deg = forecast.get("wind_deg", 230.0)
    precip = forecast.get("precipitation", 0.0)
    rain_prob = forecast.get("rain_probability", 0.0)
    uv = forecast.get("uv_index", 2.0)

    aqi_cat = "Good" if aqi <= 50 else "Moderate" if aqi <= 100 else "Unhealthy for Sensitive Groups" if aqi <= 150 else "Unhealthy"

    lines = [
        f"### 🎙️ 24-Hour Weather & Environmental Briefing: {city}",
        f"**Broadcast Time:** {get_pkt_now().strftime('%d %B %Y, %I:%M %p PKT')}",
        "",
        f"Good evening. Over the next 24 hours, **{city}** is forecasted to experience an average temperature of **{temp:.1f}°C** with relative humidity near **{hum:.0f}%**. "
        f"Winds will blow from **{wind_deg:.0f}° at {wind:.1f} m/s**, while peak UV radiation is expected around **{uv:.1f}**.",
        "",
        f"* **Air Quality (AQI):** **{aqi:.0f}** (*{aqi_cat}*)",
        f"* **Precipitation:** **{precip:.1f} mm** (*{rain_prob:.0f}% rain probability*)",
        "",
    ]

    if alerts:
        lines.append("⚠️ **Active Hazard Advisories:**")
        for a in alerts:
            lines.append(f"* **[{a['level']}]** (*{a['target_group']}*): {a['message']} — *{a['recommendation']}*")
    else:
        lines.append("✅ **Safety Status:** Atmospheric conditions remain within safe thresholds across all six monitored metrics.")

    return "\n".join(lines)


def run_weather_report_agent(state: AgentWeatherState) -> AgentWeatherState:
    city = state.get("city", "New York")
    forecast = state.get("forecast", {})
    alerts = state.get("alerts", [])

    t0 = time.time()
    groq_key = get_secret("GROQ_API_KEY")
    prompt = (
        f"Write a crisp, broadcast-news style 24-hour weather report for {city}. "
        f"Forecast: {forecast}. Active Alerts: {alerts}. "
        f"Include timestamp: {get_pkt_now().strftime('%d %B %Y, %I:%M %p PKT')}."
    )

    if groq_key:
        try:
            from langchain_groq import ChatGroq
            llm = ChatGroq(model="openai/gpt-oss-120b", api_key=groq_key, temperature=0.3, timeout=15, max_retries=2)
            resp = llm.invoke(prompt)
            report_text = resp.content
            log_agent_call("WeatherReportAgent", prompt, report_text, time.time() - t0, status="SUCCESS")
        except Exception as e:
            report_text = _deterministic_report(city, forecast, alerts)
            log_agent_call("WeatherReportAgent", prompt, report_text, time.time() - t0, status="FAILED_FALLBACK", error=str(e))
    else:
        report_text = _deterministic_report(city, forecast, alerts)
        log_agent_call("WeatherReportAgent", f"Fallback template briefing for {city}", report_text, time.time() - t0, status="SUCCESS")

    state["weather_report"] = report_text
    logs = state.get("agent_logs", [])
    logs.append({
        "agent": "WeatherReportAgent",
        "timestamp_pkt": get_pkt_now().isoformat(),
        "used_llm": bool(groq_key),
    })
    state["agent_logs"] = logs
    return state
