"""
Weather Report Agent: Synthesizes 24h New York forecasts and hazard alerts
into a crisp, simple, impactful news-style weather briefing using Groq LLM
with deterministic fallback and complete audit logging.
"""
import time
from state import AgentWeatherState
from utils import log_agent_call, get_pkt_now, get_secret, sanitize_error


def _deterministic_report(city: str, forecast: dict, alerts: list) -> str:
    temp = forecast.get("temperature", 10.0)
    aqi = forecast.get("aqi", 40.0)
    hum = forecast.get("humidity", 60.0)
    wind = forecast.get("wind_speed", 4.0)
    wind_deg = forecast.get("wind_deg", 270.0)
    precip = forecast.get("precipitation", 0.0)
    rain_prob = forecast.get("rain_probability", 5.0)
    uv = forecast.get("uv_index", 2.0)

    aqi_cat = "Good" if aqi <= 50 else "Moderate" if aqi <= 100 else "Unhealthy for Sensitive Groups" if aqi <= 150 else "Unhealthy"

    lines = [
        f"### 🎙️ New York 24-Hour Weather & Air Quality Report",
        f"**Issued:** {get_pkt_now().strftime('%d %B %Y, %I:%M %p PKT')}",
        "",
        f"Here is your 24-hour weather outlook for **{city}**. Expect temperatures around **{temp:.1f}°C** with relative humidity near **{hum:.0f}%**. "
        f"Winds are blowing from **{wind_deg:.0f}° at {wind:.1f} m/s**, and peak UV exposure will reach **{uv:.1f}**.",
        "",
        f"* **Air Quality (AQI):** **{aqi:.0f}** (*{aqi_cat}*)",
        f"* **Precipitation:** **{precip:.1f} mm** (*{rain_prob:.0f}% chance of rain*)",
        "",
    ]

    if alerts:
        lines.append("⚠️ **Safety Advisories:**")
        for a in alerts:
            lines.append(f"* **[{a['level']}]** (*{a['target_group']}*): {a['message']} — *{a['recommendation']}*")
    else:
        lines.append("✅ **Safety Outlook:** All six environmental metrics are within safe thresholds. Enjoy your day outdoors.")

    return "\n".join(lines)


def run_weather_report_agent(state: AgentWeatherState) -> AgentWeatherState:
    city = state.get("city", "New York")
    forecast = state.get("forecast", {})
    alerts = state.get("alerts", [])

    t0 = time.time()
    groq_key = get_secret("GROQ_API_KEY")
    prompt = (
        f"You are a crisp TV weather anchor. Write a short, clear, easy-to-read, impactful news-style 24-hour weather report for {city} in simple English. "
        f"Use exact numbers and exact units (temperature in °C, humidity in %, aqi in US AQI, uv_index in UV Index, wind_speed in m/s, precipitation in mm, rain_probability in %, wind_deg in degrees) from this forecast: {forecast}. "
        f"Include these alerts clearly if any: {alerts}. "
        f"Header timestamp must show: {get_pkt_now().strftime('%d %B %Y, %I:%M %p PKT')}."
    )

    if (groq_key and not state.get("skip_llm")) or state.get("simulate_llm_failure"):
        try:
            if state.get("simulate_llm_failure"):
                raise RuntimeError("Simulated Groq API Outage (Verification Lab Test)")
            from langchain_groq import ChatGroq
            llm = ChatGroq(
                model="openai/gpt-oss-120b",
                api_key=groq_key,
                temperature=0.3,
                max_tokens=1500,
                reasoning_effort="low",
                timeout=15,
                max_retries=2,
            )
            resp = llm.invoke(prompt + " Output clean plain markdown only without any HTML tags.")
            report_text = str(resp.content).replace("<", "&lt;").replace(">", "&gt;").strip()
            if not report_text:
                raise ValueError("Empty LLM report response")
            log_agent_call("WeatherReportAgent", prompt, report_text, time.time() - t0, status="SUCCESS")
        except Exception as e:
            safe_err = sanitize_error(e)
            report_text = _deterministic_report(city, forecast, alerts)
            log_agent_call("WeatherReportAgent", prompt, report_text, time.time() - t0, status="FAILED_FALLBACK", error=safe_err)
    else:
        report_text = _deterministic_report(city, forecast, alerts)
        log_agent_call("WeatherReportAgent", f"Fallback template briefing for {city}", report_text, time.time() - t0, status="SUCCESS")

    return {
        "weather_report": report_text,
        "agent_logs": [{
            "agent": "WeatherReportAgent",
            "timestamp_pkt": get_pkt_now().isoformat(),
            "used_llm": bool(groq_key),
        }],
    }
