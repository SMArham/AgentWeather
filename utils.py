"""
Utility helper functions, API connectors, and logging ledgers for AgentWeather.
"""
import os
import re
import json
import math
import random
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


def get_secret(key: str, default: Optional[str] = None) -> Optional[str]:
    """Reads config from environment variables, .env, or Streamlit Cloud st.secrets."""
    val = os.getenv(key)
    if val:
        return val
    try:
        import streamlit as st
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


def configure_langsmith() -> None:
    """Propagates LangSmith tracing credentials from .env or st.secrets to os.environ."""
    ls_key = get_secret("LANGSMITH_API_KEY")
    if ls_key:
        os.environ.setdefault("LANGSMITH_TRACING", "true")
        os.environ.setdefault("LANGSMITH_ENDPOINT", get_secret("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"))
        os.environ.setdefault("LANGSMITH_PROJECT", get_secret("LANGSMITH_PROJECT", "weather-agent"))
        os.environ.setdefault("LANGSMITH_API_KEY", ls_key)


configure_langsmith()
PKT = ZoneInfo("Asia/Karachi")

_SECRET_PATTERN = re.compile(
    r"((?:appid|token|api_key|key)=[^&\s\"']+|(?:gsk_|lsv2_|sk-|Bearer\s+)[A-Za-z0-9._-]+)",
    flags=re.IGNORECASE,
)
_PATH_PATTERN = re.compile(r"(?:[A-Za-z]:\\[^\s\"']+|/(?:Users|home|app)/[^\s\"']+)")


def sanitize_error(err: Any, max_len: int = 200) -> str:
    """Masks API keys, query tokens, and local filesystem paths before logging or UI display."""
    text = _SECRET_PATTERN.sub("[REDACTED]", str(err))
    text = _PATH_PATTERN.sub("[path]", text)
    return text[:max_len]


def get_pkt_now() -> datetime:
    """Returns current timezone-aware datetime in Pakistan Standard Time (UTC+05:00)."""
    return datetime.now(PKT)

BASE_DIR = os.path.dirname(__file__)
LOG_DIR = os.path.join(BASE_DIR, "logs")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

FORECAST_LEDGER_FILE = os.path.join(LOG_DIR, "forecast_ledger.jsonl")
AGENT_CALL_LOG_FILE = os.path.join(LOG_DIR, "agent_calls.jsonl")
FAILURE_LOG_FILE = os.path.join(LOG_DIR, "failure_log.jsonl")
DRIFT_LOG_FILE = os.path.join(LOG_DIR, "drift_log.jsonl")

import threading

_HOPSWORKS_PROJECT_CACHE = None
_HOPSWORKS_OBS_FG_CACHE = None
_HOPSWORKS_LOCK = threading.Lock()


def get_hopsworks_project():
    """
    Connects to Hopsworks Feature Store if API key is present (thread-safe cached).
    Returns None if running locally without cloud credentials.
    """
    global _HOPSWORKS_PROJECT_CACHE
    with _HOPSWORKS_LOCK:
        if _HOPSWORKS_PROJECT_CACHE is not None:
            return _HOPSWORKS_PROJECT_CACHE
        api_key = get_secret("HOPSWORKS_API_KEY")
        project_name = get_secret("HOPSWORKS_PROJECT_NAME", "Agent_Weather1")
        host = get_secret("HOPSWORKS_HOST", "eu-west.cloud.hopsworks.ai")
        if not api_key:
            return None
        try:
            import hopsworks
            _HOPSWORKS_PROJECT_CACHE = hopsworks.login(
                api_key_value=api_key,
                project=project_name,
                host=host,
                port=443,
            )
            return _HOPSWORKS_PROJECT_CACHE
        except Exception as e:
            print(f"[Hopsworks] Running in local offline mode ({sanitize_error(e)}).")
            return None


def sync_log_to_hopsworks(log_type: str, record: Dict[str, Any]) -> None:
    """Asynchronously stores observability logs in unified Hopsworks Feature Group without blocking UI."""
    if not get_secret("HOPSWORKS_API_KEY"):
        return

    def _worker():
        global _HOPSWORKS_OBS_FG_CACHE
        try:
            project = get_hopsworks_project()
            if not project:
                return
            with _HOPSWORKS_LOCK:
                if _HOPSWORKS_OBS_FG_CACHE is None:
                    fs = project.get_feature_store()
                    _HOPSWORKS_OBS_FG_CACHE = fs.get_or_create_feature_group(
                        name="agent_observability_logs",
                        version=1,
                        primary_key=["timestamp", "log_type"],
                        description="Unified Forecast Ledger, Agent Call Log, Failure Log, and Drift Log",
                        online_enabled=True,
                        time_travel_format="HUDI",
                    )
                row = {
                    "timestamp": str(record.get("timestamp", get_pkt_now().isoformat())),
                    "log_type": log_type,
                    "payload": json.dumps(record),
                }
                _HOPSWORKS_OBS_FG_CACHE.insert(pd.DataFrame([row]), write_options={"wait_for_job": False})
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True).start()

TARGET_CITY = "New York"
TARGET_LAT = 40.7128
TARGET_LON = -74.0060
CITY_COORDS = {"New York": (TARGET_LAT, TARGET_LON)}

def fetch_open_meteo_live(city: str = TARGET_CITY) -> Optional[Dict[str, Any]]:
    """
    Fetches real-time weather and air-quality data for New York from Open-Meteo APIs (keyless).
    """
    latitude, longitude = CITY_COORDS.get(city, (TARGET_LAT, TARGET_LON))
    try:
        import urllib.request
        weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={latitude}&longitude={longitude}&current=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m,uv_index"
        aqi_url = f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={latitude}&longitude={longitude}&current=us_aqi,pm10,pm2_5"
        
        req_w = urllib.request.Request(weather_url, headers={"User-Agent": "AgentWeather/1.0"})
        with urllib.request.urlopen(req_w, timeout=8) as resp:
            data_w = json.loads(resp.read().decode())["current"]
            
        req_a = urllib.request.Request(aqi_url, headers={"User-Agent": "AgentWeather/1.0"})
        with urllib.request.urlopen(req_a, timeout=8) as resp:
            data_a = json.loads(resp.read().decode())["current"]
            
        return {
            "source": "Open-Meteo_Live",
            "temperature": float(data_w.get("temperature_2m", 15.0)),
            "humidity": float(data_w.get("relative_humidity_2m", 60.0)),
            "wind_speed": round(float(data_w.get("wind_speed_10m", 10.0)) / 3.6, 2),  # km/h to m/s
            "wind_deg": float(data_w.get("wind_direction_10m", 240.0)),
            "precipitation": float(data_w.get("precipitation", 0.0)),
            "uv_index": float(data_w.get("uv_index", 0.0)),
            "aqi": float(data_a.get("us_aqi", 45.0)),
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    except Exception:
        return None

def fetch_open_meteo_history(city: str = "New York", days: int = 730) -> Optional[pd.DataFrame]:
    """
    Fetches real historical hourly Weather + AQI + UV data from Open-Meteo Archive APIs (keyless).
    Default: 730 days (2 years = ~17,520 hourly records).
    """
    from datetime import timedelta
    latitude, longitude = CITY_COORDS.get(city, CITY_COORDS["New York"])
    end_date = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")
    start_date = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
    try:
        import urllib.request
        w_url = (
            f"https://archive-api.open-meteo.com/v1/archive?latitude={latitude}&longitude={longitude}"
            f"&start_date={start_date}&end_date={end_date}"
            f"&hourly=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m&timezone=UTC"
        )
        a_url = (
            f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={latitude}&longitude={longitude}"
            f"&start_date={start_date}&end_date={end_date}"
            f"&hourly=us_aqi,uv_index&timezone=UTC"
        )
        with urllib.request.urlopen(urllib.request.Request(w_url, headers={"User-Agent": "AgentWeather/1.0"}), timeout=25) as r1:
            w_hourly = json.loads(r1.read().decode())["hourly"]
        with urllib.request.urlopen(urllib.request.Request(a_url, headers={"User-Agent": "AgentWeather/1.0"}), timeout=25) as r2:
            a_hourly = json.loads(r2.read().decode())["hourly"]

        df_w = pd.DataFrame({
            "timestamp": w_hourly["time"],
            "temperature": w_hourly["temperature_2m"],
            "humidity": w_hourly["relative_humidity_2m"],
            "precipitation": w_hourly["precipitation"],
            "wind_speed": [round(float(x) / 3.6, 2) if x is not None else np.nan for x in w_hourly["wind_speed_10m"]],
            "wind_deg": w_hourly["wind_direction_10m"],
        })
        df_a = pd.DataFrame({
            "timestamp": a_hourly["time"],
            "aqi": a_hourly["us_aqi"],
            "uv_index": a_hourly["uv_index"],
        })
        df = pd.merge(df_w, df_a, on="timestamp", how="inner")
        df["city"] = city
        return df
    except Exception as e:
        print(f"[Open-Meteo History Error] {e}")
        return None

def fetch_raw_openweather(city: str = "New York", api_key: Optional[str] = None) -> Dict[str, Any]:
    """Fetches real OpenWeather data, falls back to Open-Meteo Live, then simulation."""
    api_key = api_key or get_secret("OPENWEATHER_API_KEY")
    if api_key:
        try:
            import requests
            url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
            res = requests.get(url, timeout=8)
            if res.status_code == 200:
                d = res.json()
                om_live = fetch_open_meteo_live(city)
                live_uv = om_live["uv_index"] if om_live else max(0.0, round(8.0 * max(0.0, math.sin((get_pkt_now().hour - 6) * math.pi / 12)), 1))
                return {
                    "source": "OpenWeather_Live",
                    "temperature": float(d["main"]["temp"]),
                    "humidity": float(d["main"]["humidity"]),
                    "wind_speed": float(d["wind"]["speed"]),
                    "wind_deg": float(d["wind"].get("deg", 230.0)),
                    "precipitation": float(d.get("rain", {}).get("1h", 0.0)),
                    "uv_index": float(live_uv),
                    "timestamp": datetime.now(timezone.utc).isoformat()
                }
        except Exception:
            pass

    # Fallback to keyless Open-Meteo live API
    live_open_meteo = fetch_open_meteo_live(city)
    if live_open_meteo:
        return live_open_meteo

    now = datetime.now(timezone.utc)
    hour = now.hour
    temp = 27.0 + 6.0 * math.sin((hour - 9) * math.pi / 12) + random.uniform(-0.8, 0.8)
    hum = max(35.0, min(90.0, 70.0 - (temp - 24.0) * 2.5 + random.uniform(-2, 2)))
    wind_spd = round(random.gauss(5.2, 1.2), 1)
    wind_deg = round(random.uniform(210, 270), 1) # Southwest sea breeze
    precip = round(random.exponential(1.0) if random.random() < 0.05 else 0.0, 2)
    uv_val = max(0.0, round(9.0 * max(0.0, math.sin((hour - 6) * math.pi / 12)) + random.uniform(-0.3, 0.3), 1))

    return {
        "source": "OpenWeather_Simulated",
        "temperature": round(temp, 2),
        "humidity": round(hum, 1),
        "wind_speed": max(1.0, wind_spd),
        "wind_deg": wind_deg,
        "precipitation": precip,
        "uv_index": uv_val,
        "timestamp": now.isoformat()
    }

def fetch_raw_aqicn(city: str = "New York", api_token: Optional[str] = None) -> Dict[str, Any]:
    """Fetches real AQICN pollutant data or realistic observation."""
    api_token = api_token or get_secret("AQICN_API_TOKEN")
    if api_token:
        try:
            import requests
            url = f"https://api.waqi.info/feed/{city}/?token={api_token}"
            res = requests.get(url, timeout=8)
            if res.status_code == 200:
                payload = res.json()
                if payload.get("status") == "ok":
                    return {
                        "source": "AQICN_Live",
                        "aqi": float(payload["data"].get("aqi", 130)),
                        "timestamp": datetime.now(timezone.utc).isoformat()
                    }
        except Exception:
            pass

    now = datetime.now(timezone.utc)
    hour = now.hour
    base_aqi = 125.0 + 25.0 * math.sin((hour - 8) * math.pi / 8) + random.gauss(0, 10)
    return {
        "source": "AQICN_Simulated",
        "aqi": max(30.0, min(350.0, round(base_aqi, 1))),
        "timestamp": now.isoformat()
    }

def log_forecast_ledger(city: str, forecast_dict: Dict[str, float]) -> None:
    """Logs model forecasts to the Forecast Ledger in PKT."""
    record = {
        "timestamp": get_pkt_now().isoformat(),
        "city": city,
        "horizon": "24h",
        "predictions": forecast_dict
    }
    with open(FORECAST_LEDGER_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    sync_log_to_hopsworks("forecast_ledger", record)

def log_agent_call(agent_name: str, prompt: str, response: str, latency_sec: float, status: str = "SUCCESS", error: Optional[str] = None) -> None:
    """Logs LLM and agent decisions; failed calls are also recorded in failure_log.jsonl."""
    record = {
        "timestamp": get_pkt_now().isoformat(),
        "agent": agent_name,
        "prompt": prompt[:150],
        "response": response[:200],
        "latency_sec": round(latency_sec, 3),
        "status": status
    }
    if error:
        record["error"] = sanitize_error(error)
    with open(AGENT_CALL_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    sync_log_to_hopsworks("agent_call_log", record)
    if status != "SUCCESS":
        with open(FAILURE_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        sync_log_to_hopsworks("failure_log", record)

def log_drift_event(metric: str, drift_type: str, score: float, threshold: float, action: str) -> None:
    """Logs data or model drift alerts in PKT."""
    record = {
        "timestamp": get_pkt_now().isoformat(),
        "metric": metric,
        "drift_type": drift_type,
        "score": round(score, 4),
        "threshold": threshold,
        "action": action
    }
    with open(DRIFT_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    sync_log_to_hopsworks("drift_log", record)

def read_ledger_records(file_path: str, limit: int = 10) -> List[Dict[str, Any]]:
    """Reads latest JSONL records for the dashboard."""
    if not os.path.exists(file_path):
        return []
    records = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    records.append(json.loads(line.strip()))
                except Exception:
                    continue
    return records[-limit:]
